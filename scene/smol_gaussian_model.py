#
# Smol-GS Abstract Gaussian Parameter Representation & Formal Attribute Decoder (Step 3.4)
#
# Implements the independent Abstract Gaussian data representation
# (_xyz, _feature, _scaling_controller), wraps the formal five-MLP
# SmolAttributeDecoder (Smol-GS v3 Sec. 3.2-3.3 & Appendix A.4 Table A6),
# and manages parameters, optimizer registration (8 groups), and serialization.
#

import os
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from plyfile import PlyData, PlyElement
from simple_knn._C import distCUDA2
from torch import nn

from scene.smol_attribute_decoder import SmolAttributeDecoder
from utils.general_utils import get_expon_lr_func
from utils.graphics_utils import BasicPointCloud
from utils.smol_dedup import SmolGeometrySnapshot, build_geometry_compression_snapshot
from utils.smol_geometry import (
    SmolAABB,
    compute_aabb,
    validate_geometry_metadata,
    xyz_to_octree_binary_code,
)
from utils.system_utils import mkdir_p


def normalize_pos_encoding_mode(mode: str) -> str:
    """Normalize public/internal positional encoding names to SmolAttributeDecoder modes."""
    mapping = {
        "none": "zero_placeholder",
        "zero_placeholder": "zero_placeholder",
        "octree": "octree_code",
        "octree_code": "octree_code",
    }
    if mode not in mapping:
        raise ValueError(
            f"Unsupported positional encoding mode {mode!r}; "
            "expected 'none'/'zero_placeholder' or 'octree'/'octree_code'."
        )
    return mapping[mode]


def public_pos_encoding_name(internal_mode: str) -> str:
    """Convert internal SmolAttributeDecoder mode to user-facing ('none' | 'octree')."""
    normalized = normalize_pos_encoding_mode(internal_mode)
    return "octree" if normalized == "octree_code" else "none"


class SmolGaussianModel(nn.Module):
    """Independent Abstract Gaussian representation and formal decoder for Smol-GS.

    Each Abstract Gaussian i in {0, ..., N - 1} owns:
      - _xyz: [N, 3], continuous 3D center coordinate (Smol-GS v3 Sec. 3.3).
      - _feature: [N, feat_dim], abstract splat-wise feature (default feat_dim=8).
      - _scaling_controller: [N, 3], log-space size bound controller s > 0
        (Sec. 3.3 Eq. (3); NOT final 3DGS scale).
    Plus a single SmolAttributeDecoder owning the five independent MLPs (Table A6):
      - mlp_opacity, mlp_color, mlp_rotation, mlp_scaling, mlp_oct.
    """

    FORMAT_NAME = "smol_gs_abstract_gaussian"
    FORMAT_VERSION = 3
    DECODER_VERSION = "smol_gs_v3_step3"
    REPRESENTATION_NAME = "abstract_gaussian"
    LEGACY_PLY_PREFIXES = (
        "f_offset_",
        "f_mask_",
        "f_anchor_feat_",
        "f_dc_",
        "f_rest_",
    )
    PARAM_ATTR_MAP = {
        "xyz": "_xyz",
        "feature": "_feature",
        "scaling_controller": "_scaling_controller",
    }
    MLP_ATTR_NAMES = SmolAttributeDecoder.MLP_NAMES

    def __init__(
        self,
        feat_dim: int = 8,
        feat_init_std: float = 0.01,
        scale_xyz_lr_by_extent: bool = False,
        octree_depth: int = 16,
        octree_embedding_dim: int = 8,
        pos_enc_dim: Optional[int] = None,
        mlp_hidden_dim: int = 128,
        octree_hidden_dim: int = 64,
        mlp_num_layers: int = 3,
        pos_encoding_mode: str = "zero_placeholder",
        positional_encoding: Optional[str] = None,
        aabb_update_mode: str = "dynamic",
        aabb_oob_policy: str = "raise",
        device: str = "cuda",
    ):
        super().__init__()
        if feat_dim <= 0:
            raise ValueError(f"feat_dim must be positive, got {feat_dim}.")
        if feat_init_std <= 0:
            raise ValueError(f"feat_init_std must be positive, got {feat_init_std}.")
        if octree_depth <= 0:
            raise ValueError(f"octree_depth must be positive, got {octree_depth}.")
        if pos_enc_dim is not None:
            if pos_enc_dim <= 0:
                raise ValueError(
                    f"pos_enc_dim must be positive for the formal Step 3 decoder, got {pos_enc_dim}."
                )
            octree_embedding_dim = int(pos_enc_dim)
        if octree_embedding_dim <= 0:
            raise ValueError(
                f"octree_embedding_dim must be positive, got {octree_embedding_dim}."
            )
        if mlp_hidden_dim <= 0:
            raise ValueError(f"mlp_hidden_dim must be positive, got {mlp_hidden_dim}.")
        if octree_hidden_dim <= 0:
            raise ValueError(f"octree_hidden_dim must be positive, got {octree_hidden_dim}.")
        if mlp_num_layers < 1:
            raise ValueError(f"mlp_num_layers must be >= 1, got {mlp_num_layers}.")
        raw_pe_mode = pos_encoding_mode if positional_encoding is None else positional_encoding
        normalized_pe_mode = normalize_pos_encoding_mode(raw_pe_mode)
        if aabb_update_mode not in ("dynamic", "frozen"):
            raise ValueError(
                f"Unsupported aabb_update_mode {aabb_update_mode!r}; expected 'dynamic' or 'frozen'."
            )
        if aabb_oob_policy not in ("raise", "clamp"):
            raise ValueError(
                f"Unsupported aabb_oob_policy {aabb_oob_policy!r}; expected 'raise' or 'clamp'."
            )

        self.feat_dim = int(feat_dim)
        self.feat_init_std = float(feat_init_std)
        # Engineering assumption (Step 2.2 / Step 3.2): Table A5 specifies raw x lr
        # 0.0002 -> 1e-5 without stating whether spatial_lr_scale is applied.
        self.scale_xyz_lr_by_extent = bool(scale_xyz_lr_by_extent)
        self.octree_depth = int(octree_depth)
        self.octree_embedding_dim = int(octree_embedding_dim)
        self.mlp_hidden_dim = int(mlp_hidden_dim)
        self.octree_hidden_dim = int(octree_hidden_dim)
        self.mlp_num_layers = int(mlp_num_layers)
        self.pos_encoding_mode = normalized_pe_mode
        self.aabb_update_mode = str(aabb_update_mode)
        self.aabb_oob_policy = str(aabb_oob_policy)
        self.device = torch.device(device)
        self._aabb: Optional[SmolAABB] = None

        # Core learnable parameters (empty until create_from_pcd / load / restore)
        self._xyz = torch.empty(0, 3, dtype=torch.float32, device=self.device)
        self._feature = torch.empty(0, self.feat_dim, dtype=torch.float32, device=self.device)
        self._scaling_controller = torch.empty(0, 3, dtype=torch.float32, device=self.device)

        # Engineering assumption (Step 2.2 / Step 3.2): store scaling_controller in
        # log-space and apply exp() so the size bound s > 0 holds strictly in Eq. (3).
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log
        self.rotation_activation = torch.nn.functional.normalize

        self._init_decoder_mlps()

        self.optimizer: Optional[torch.optim.Adam] = None
        self._lr_schedulers: Dict[str, Any] = {}
        self._lr_configs: Dict[str, Dict[str, Any]] = {}
        self.current_iteration: int = 0
        self.spatial_lr_scale: float = 1.0

    def _init_decoder_mlps(self) -> None:
        self.attribute_decoder = SmolAttributeDecoder(
            feature_dim=self.feat_dim,
            octree_depth=self.octree_depth,
            octree_embedding_dim=self.octree_embedding_dim,
            attribute_hidden_dim=self.mlp_hidden_dim,
            octree_hidden_dim=self.octree_hidden_dim,
            mlp_num_layers=self.mlp_num_layers,
        ).to(self.device)

    @property
    def pos_enc_dim(self) -> int:
        return self.octree_embedding_dim

    @property
    def octree_code_dim(self) -> int:
        return self.attribute_decoder.octree_code_dim

    @property
    def augmented_feature_dim(self) -> int:
        return self.attribute_decoder.augmented_feature_dim

    @property
    def get_attribute_decoder(self) -> SmolAttributeDecoder:
        return self.attribute_decoder

    # Read-only @property proxies prevent duplicate submodule registration in self._modules.
    @property
    def mlp_opacity(self) -> nn.Module:
        return self.attribute_decoder.mlp_opacity

    @property
    def mlp_color(self) -> nn.Module:
        return self.attribute_decoder.mlp_color

    @property
    def mlp_rotation(self) -> nn.Module:
        return self.attribute_decoder.mlp_rotation

    @property
    def mlp_scaling(self) -> nn.Module:
        return self.attribute_decoder.mlp_scaling

    @property
    def mlp_oct(self) -> nn.Module:
        return self.attribute_decoder.mlp_oct

    @property
    def num_gaussians(self) -> int:
        return int(self._xyz.shape[0])

    @property
    def positional_encoding(self) -> str:
        return public_pos_encoding_name(self.pos_encoding_mode)

    def set_positional_encoding(self, mode: str) -> None:
        """Toggle positional encoding mode ('none' | 'octree' | 'zero_placeholder' | 'octree_code')."""
        self.pos_encoding_mode = normalize_pos_encoding_mode(mode)

    @property
    def aabb(self) -> Optional[SmolAABB]:
        return self._aabb

    @torch.no_grad()
    def update_aabb(self, freeze: bool = False) -> SmolAABB:
        """Recompute tight global AABB over ALL N Gaussians without modifying _xyz."""
        computed = compute_aabb(
            self._xyz.detach(),
            depth=self.octree_depth,
            is_frozen=bool(freeze),
        )
        self._aabb = computed
        if freeze:
            self.aabb_update_mode = "frozen"
        return computed

    def set_aabb(self, aabb: SmolAABB, freeze: bool = True) -> None:
        """Validate and set an explicit global AABB aligned with octree_depth and MLP_oct."""
        validate_geometry_metadata(
            aabb,
            depth=self.octree_depth,
            expected_mlp_oct_in_dim=self.octree_code_dim,
        )
        stored = aabb.to(device=self.device, dtype=torch.float32)
        if freeze:
            stored = stored.freeze()
            self.aabb_update_mode = "frozen"
        self._aabb = stored

    @torch.no_grad()
    def compute_octree_positional_code(
        self,
        aabb: Optional[SmolAABB] = None,
        validate_inputs: bool = True,
        return_details: bool = False,
    ):
        """Compute fresh [N, 3R] binary Morton positional codes from global continuous _xyz.

        Always operates under torch.no_grad() on ALL N Gaussians using a global AABB,
        never mutates _xyz, never deduplicates Gaussians, and never reuses stale codes
        when _xyz updates.
        """
        num_pts = self.num_gaussians
        if num_pts == 0:
            empty_code = torch.empty(
                (0, self.octree_code_dim),
                dtype=self._feature.dtype,
                device=self.device,
            )
            if not return_details:
                return empty_code
            return {
                "octree_code": empty_code,
                "voxel_indices": torch.empty((0, 3), dtype=torch.int64, device=self.device),
                "morton_codes": torch.empty((0,), dtype=torch.int64, device=self.device),
                "aabb": self._aabb,
            }

        if aabb is not None:
            validate_geometry_metadata(
                aabb,
                depth=self.octree_depth,
                expected_mlp_oct_in_dim=self.octree_code_dim,
            )
            active_aabb = aabb.to(device=self.device, dtype=torch.float32)
        elif self.aabb_update_mode == "dynamic" or self._aabb is None:
            active_aabb = self.update_aabb(freeze=False)
        else:
            validate_geometry_metadata(
                self._aabb,
                depth=self.octree_depth,
                expected_mlp_oct_in_dim=self.octree_code_dim,
            )
            active_aabb = self._aabb

        binary_code, voxel_indices, morton_codes = xyz_to_octree_binary_code(
            xyz=self._xyz.detach(),
            aabb=active_aabb,
            depth=self.octree_depth,
            out_of_bounds=self.aabb_oob_policy,
            dtype=self._feature.dtype,
            validate_inputs=validate_inputs,
        )
        if not return_details:
            return binary_code
        return {
            "octree_code": binary_code,
            "voxel_indices": voxel_indices,
            "morton_codes": morton_codes,
            "aabb": active_aabb,
        }

    @property
    def get_xyz(self) -> torch.Tensor:
        return self._xyz

    @property
    def get_feature(self) -> torch.Tensor:
        return self._feature

    @property
    def get_scaling_controller(self) -> torch.Tensor:
        return self.scaling_activation(self._scaling_controller)

    @property
    def get_scaling_controller_raw(self) -> torch.Tensor:
        return self._scaling_controller

    @property
    def get_opacity_mlp(self) -> nn.Module:
        return self.attribute_decoder.mlp_opacity

    @property
    def get_color_mlp(self) -> nn.Module:
        return self.attribute_decoder.mlp_color

    @property
    def get_rotation_mlp(self) -> nn.Module:
        return self.attribute_decoder.mlp_rotation

    @property
    def get_scaling_mlp(self) -> nn.Module:
        return self.attribute_decoder.mlp_scaling

    @property
    def get_octree_mlp(self) -> nn.Module:
        return self.attribute_decoder.mlp_oct

    @property
    def get_anchor(self) -> torch.Tensor:
        # [COMPATIBILITY-ONLY] Read-only alias for legacy point-count logging.
        # Must NOT participate in Anchor-Offset computations; remove once train.py uses num_gaussians.
        return self.get_xyz

    def _validate_parameter_consistency(self) -> None:
        n_pts = self._xyz.shape[0]
        expected_shapes = {
            "_xyz": (n_pts, 3),
            "_feature": (n_pts, self.feat_dim),
            "_scaling_controller": (n_pts, 3),
        }
        for attr_name, expected in expected_shapes.items():
            tensor = getattr(self, attr_name)
            if tuple(tensor.shape) != expected:
                raise ValueError(
                    f"{attr_name} shape mismatch: expected {expected}, got {tuple(tensor.shape)}."
                )
            if not torch.isfinite(tensor).all():
                raise ValueError(f"{attr_name} contains NaN or Inf values.")

    def _compute_initial_dist2(self, points_tensor: torch.Tensor) -> torch.Tensor:
        num_pts = points_tensor.shape[0]
        if points_tensor.is_cuda and num_pts >= 4:
            dist2 = distCUDA2(points_tensor).float()
        elif num_pts == 1:
            dist2 = torch.ones(1, dtype=torch.float32, device=points_tensor.device)
        else:
            k_nn = min(3, num_pts - 1)
            sq_dists = torch.cdist(points_tensor, points_tensor, p=2) ** 2
            sq_dists.fill_diagonal_(float("inf"))
            nearest, _ = torch.topk(sq_dists, k=k_nn, dim=1, largest=False)
            dist2 = nearest.mean(dim=1)
        return torch.clamp_min(dist2, 1e-7)

    def create_from_pcd(
        self,
        pcd: BasicPointCloud,
        spatial_lr_scale: float,
        generator: Optional[torch.Generator] = None,
    ) -> None:
        """Initialize N independent Abstract Gaussians directly from an SfM point cloud."""
        points = np.asarray(pcd.points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] == 0:
            raise ValueError(f"pcd.points must have shape [N, 3] with N > 0, got {points.shape}.")
        if not np.isfinite(points).all():
            raise ValueError("pcd.points contains NaN or Inf values.")

        self.spatial_lr_scale = float(spatial_lr_scale)
        fused_points = torch.tensor(np.ascontiguousarray(points), dtype=torch.float32, device=self.device)
        num_pts = fused_points.shape[0]

        dist2 = self._compute_initial_dist2(fused_points)
        scale_ctrl = self.scaling_inverse_activation(torch.sqrt(dist2)).unsqueeze(-1).repeat(1, 3)

        # Engineering assumption (Step 2.2 / Step 3.2): Sec. 3.5 specifies random
        # feature initialization without distribution details; use zero-mean Gaussian.
        features = (
            torch.randn(
                (num_pts, self.feat_dim),
                dtype=torch.float32,
                device=self.device,
                generator=generator,
            )
            * self.feat_init_std
        )

        self._xyz = nn.Parameter(fused_points.requires_grad_(True))
        self._feature = nn.Parameter(features.requires_grad_(True))
        self._scaling_controller = nn.Parameter(scale_ctrl.requires_grad_(True))
        self._validate_parameter_consistency()
        self._aabb = compute_aabb(
            self._xyz.detach(),
            depth=self.octree_depth,
            is_frozen=(self.aabb_update_mode == "frozen"),
        )

    def _build_lr_configs(self, training_args: Any = None) -> Dict[str, Dict[str, float]]:
        xyz_scale = self.spatial_lr_scale if self.scale_xyz_lr_by_extent else 1.0
        xyz_init = float(getattr(training_args, "smol_xyz_lr_init", 0.0002)) * xyz_scale
        xyz_final = float(getattr(training_args, "smol_xyz_lr_final", 1e-5)) * xyz_scale
        xyz_max_steps = int(getattr(training_args, "smol_xyz_lr_max_steps", 30_000))

        feat_init = float(getattr(training_args, "smol_feature_lr_init", 0.0075))
        feat_final = float(getattr(training_args, "smol_feature_lr_final", 0.0075))
        feat_max_steps = int(getattr(training_args, "smol_feature_lr_max_steps", 30_000))

        scale_init = float(getattr(training_args, "smol_scaling_ctrl_lr_init", 0.01))
        scale_final = float(getattr(training_args, "smol_scaling_ctrl_lr_final", 0.002))
        scale_max_steps = int(getattr(training_args, "smol_scaling_ctrl_lr_max_steps", 30_000))

        mlp_max_steps = int(getattr(training_args, "smol_mlp_lr_max_steps", 30_000))

        return {
            "xyz": {"lr_init": xyz_init, "lr_final": xyz_final, "max_steps": xyz_max_steps},
            "feature": {"lr_init": feat_init, "lr_final": feat_final, "max_steps": feat_max_steps},
            "scaling_controller": {"lr_init": scale_init, "lr_final": scale_final, "max_steps": scale_max_steps},
            "mlp_opacity": {
                "lr_init": float(getattr(training_args, "smol_mlp_opacity_lr_init", 0.002)),
                "lr_final": float(getattr(training_args, "smol_mlp_opacity_lr_final", 2e-5)),
                "max_steps": mlp_max_steps,
            },
            "mlp_color": {
                "lr_init": float(getattr(training_args, "smol_mlp_color_lr_init", 0.008)),
                "lr_final": float(getattr(training_args, "smol_mlp_color_lr_final", 5e-5)),
                "max_steps": mlp_max_steps,
            },
            "mlp_rotation": {
                "lr_init": float(getattr(training_args, "smol_mlp_rotation_lr_init", 0.004)),
                "lr_final": float(getattr(training_args, "smol_mlp_rotation_lr_final", 0.004)),
                "max_steps": mlp_max_steps,
            },
            "mlp_scaling": {
                "lr_init": float(getattr(training_args, "smol_mlp_scaling_lr_init", 0.004)),
                "lr_final": float(getattr(training_args, "smol_mlp_scaling_lr_final", 0.004)),
                "max_steps": mlp_max_steps,
            },
            "mlp_oct": {
                "lr_init": float(getattr(training_args, "smol_mlp_oct_lr_init", 0.008)),
                "lr_final": float(getattr(training_args, "smol_mlp_oct_lr_final", 0.008)),
                "max_steps": mlp_max_steps,
            },
        }

    def training_setup(self, training_args: Any = None) -> None:
        """Register Abstract Gaussian parameters and 5 decoder MLPs with Table A5 LR schedulers."""
        if self.num_gaussians == 0:
            raise RuntimeError("Cannot setup optimizer before initializing parameters.")
        self._validate_parameter_consistency()

        if training_args is not None and hasattr(training_args, "smol_scale_xyz_lr_by_extent"):
            self.scale_xyz_lr_by_extent = bool(training_args.smol_scale_xyz_lr_by_extent)

        lr_configs = self._build_lr_configs(training_args)
        param_groups = [
            {"params": [self._xyz], "lr": lr_configs["xyz"]["lr_init"], "name": "xyz"},
            {"params": [self._feature], "lr": lr_configs["feature"]["lr_init"], "name": "feature"},
            {
                "params": [self._scaling_controller],
                "lr": lr_configs["scaling_controller"]["lr_init"],
                "name": "scaling_controller",
            },
            {
                "params": list(self.mlp_opacity.parameters()),
                "lr": lr_configs["mlp_opacity"]["lr_init"],
                "name": "mlp_opacity",
            },
            {
                "params": list(self.mlp_color.parameters()),
                "lr": lr_configs["mlp_color"]["lr_init"],
                "name": "mlp_color",
            },
            {
                "params": list(self.mlp_rotation.parameters()),
                "lr": lr_configs["mlp_rotation"]["lr_init"],
                "name": "mlp_rotation",
            },
            {
                "params": list(self.mlp_scaling.parameters()),
                "lr": lr_configs["mlp_scaling"]["lr_init"],
                "name": "mlp_scaling",
            },
            {
                "params": list(self.mlp_oct.parameters()),
                "lr": lr_configs["mlp_oct"]["lr_init"],
                "name": "mlp_oct",
            },
        ]

        self.optimizer = torch.optim.Adam(param_groups, lr=0.0, eps=1e-15)
        self._lr_configs = {name: dict(cfg) for name, cfg in lr_configs.items()}
        self.current_iteration = 0
        self._lr_schedulers = {
            name: get_expon_lr_func(
                lr_init=cfg["lr_init"],
                lr_final=cfg["lr_final"],
                lr_delay_steps=0,
                lr_delay_mult=1.0,
                max_steps=cfg["max_steps"],
            )
            for name, cfg in lr_configs.items()
        }
        self.verify_optimizer_registration()

    def verify_optimizer_registration(self) -> None:
        """Verify 1-to-1 optimizer registration with no duplicates, unmanaged params, or legacy groups."""
        if self.optimizer is None:
            raise RuntimeError("Optimizer is not initialized.")

        registered_ids: List[int] = []
        group_names: List[str] = []
        legacy_names = {"anchor", "offset", "mask", "anchor_feat", "scaling", "rotation", "opacity"}

        for group in self.optimizer.param_groups:
            name = group.get("name")
            if name in legacy_names:
                raise AssertionError(f"Legacy Anchor-Offset param group detected: {name}")
            if name in self.PARAM_ATTR_MAP:
                if len(group["params"]) != 1:
                    raise AssertionError(f"Per-Gaussian group '{name}' must hold exactly 1 tensor.")
            elif name in self.MLP_ATTR_NAMES:
                if len(group["params"]) < 1:
                    raise AssertionError(f"Decoder group '{name}' must hold at least 1 tensor.")
            else:
                raise AssertionError(f"Unexpected optimizer param group: {name}")
            group_names.append(name)
            registered_ids.extend(id(p) for p in group["params"])

        if len(set(registered_ids)) != len(registered_ids):
            raise AssertionError("Duplicate parameter detected in optimizer param_groups.")

        model_param_ids = [id(p) for p in self.parameters() if p.requires_grad]
        if set(model_param_ids) != set(registered_ids):
            raise AssertionError("Mismatch between trainable nn.Parameters and optimizer param_groups.")

        if set(group_names) != set(self._lr_schedulers.keys()):
            raise AssertionError("Mismatch between optimizer group names and LR schedulers.")

    def update_learning_rate(self, iteration: int) -> Dict[str, float]:
        """Update learning rate per step following Smol-GS v3 Appendix A.2 Eq. (9)."""
        if self.optimizer is None:
            raise RuntimeError("Optimizer is not initialized.")

        self.current_iteration = int(iteration)
        updated: Dict[str, float] = {}
        for param_group in self.optimizer.param_groups:
            name = param_group["name"]
            lr = float(self._lr_schedulers[name](self.current_iteration))
            param_group["lr"] = lr
            updated[name] = lr
        return updated

    def audit_optimizer_state(self) -> Dict[str, Any]:
        """Audit optimizer parameter groups, scheduler alignment, and active status."""
        self.verify_optimizer_registration()
        groups_info: List[Dict[str, Any]] = []
        total_elements = 0
        for group in self.optimizer.param_groups:
            name = group["name"]
            params = group["params"]
            num_elems = sum(int(p.numel()) for p in params)
            total_elements += num_elems
            cfg = self._lr_configs.get(name, {})
            has_state = any(p in self.optimizer.state for p in params)
            if name == "mlp_oct" and self.pos_encoding_mode == "zero_placeholder":
                active = False
                status = "registered_bypassed_zero_placeholder"
            else:
                active = True
                status = "active"
            groups_info.append(
                {
                    "name": name,
                    "num_tensors": len(params),
                    "num_elements": num_elems,
                    "active_in_current_mode": active,
                    "status": status,
                    "lr_init": float(cfg.get("lr_init", group["lr"])),
                    "lr_final": float(cfg.get("lr_final", group["lr"])),
                    "max_steps": int(cfg.get("max_steps", 30_000)),
                    "current_lr": float(group["lr"]),
                    "has_adam_state": has_state,
                    "device": str(params[0].device),
                }
            )
        return {
            "num_groups": len(groups_info),
            "total_elements": total_elements,
            "current_iteration": self.current_iteration,
            "pos_encoding_mode": self.pos_encoding_mode,
            "positional_encoding": self.positional_encoding,
            "aabb_update_mode": self.aabb_update_mode,
            "groups": groups_info,
        }

    def _update_optimizer_tensor(
        self,
        group: Dict[str, Any],
        new_tensor: torch.Tensor,
        mode: str,
        keep_mask: Optional[torch.Tensor] = None,
    ) -> nn.Parameter:
        old_param = group["params"][0]
        stored_state = self.optimizer.state.get(old_param, None)
        if mode == "replace":
            new_param_data = new_tensor.detach()
        elif mode == "cat":
            new_param_data = torch.cat((old_param.detach(), new_tensor.detach()), dim=0)
        elif mode == "prune":
            new_param_data = old_param.detach()[keep_mask]
        else:
            raise ValueError(f"Unknown optimizer update mode: {mode}")

        new_param = nn.Parameter(new_param_data.requires_grad_(True))
        if stored_state is not None:
            new_state = dict(stored_state)
            if mode == "replace":
                new_state["exp_avg"] = torch.zeros_like(new_param_data)
                new_state["exp_avg_sq"] = torch.zeros_like(new_param_data)
            elif mode == "cat":
                zeros_ext = torch.zeros_like(new_tensor.detach())
                new_state["exp_avg"] = torch.cat((stored_state["exp_avg"], zeros_ext), dim=0)
                new_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], zeros_ext), dim=0)
            elif mode == "prune":
                new_state["exp_avg"] = stored_state["exp_avg"][keep_mask]
                new_state["exp_avg_sq"] = stored_state["exp_avg_sq"][keep_mask]
            del self.optimizer.state[old_param]
            self.optimizer.state[new_param] = new_state

        group["params"][0] = new_param
        setattr(self, self.PARAM_ATTR_MAP[group["name"]], new_param)
        return new_param

    def replace_tensor_to_optimizer(self, tensor: torch.Tensor, name: str) -> Dict[str, nn.Parameter]:
        """Replace one per-Gaussian registered tensor and reset its Adam moments."""
        if self.optimizer is None:
            raise RuntimeError("Optimizer is not initialized.")
        if name not in self.PARAM_ATTR_MAP:
            raise KeyError(f"'{name}' is not a per-Gaussian parameter group.")
        updated: Dict[str, nn.Parameter] = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                updated[name] = self._update_optimizer_tensor(group, tensor, mode="replace")
        return updated

    def cat_tensors_to_optimizer(self, tensors_dict: Dict[str, torch.Tensor]) -> Dict[str, nn.Parameter]:
        """Append new Abstract Gaussians to per-Gaussian parameter groups and Adam states."""
        if self.optimizer is None:
            raise RuntimeError("Optimizer is not initialized.")
        updated: Dict[str, nn.Parameter] = {}
        for group in self.optimizer.param_groups:
            name = group["name"]
            if name not in self.PARAM_ATTR_MAP:
                continue
            if name not in tensors_dict:
                raise KeyError(f"Missing extension tensor for parameter group '{name}'.")
            updated[name] = self._update_optimizer_tensor(group, tensors_dict[name], mode="cat")
        self._validate_parameter_consistency()
        return updated

    def prune_tensors_in_optimizer(self, keep_mask: torch.Tensor) -> Dict[str, nn.Parameter]:
        """Prune Abstract Gaussians across per-Gaussian parameter groups and Adam states."""
        if self.optimizer is None:
            raise RuntimeError("Optimizer is not initialized.")
        keep_mask = keep_mask.to(dtype=torch.bool, device=self._xyz.device)
        if keep_mask.ndim != 1 or keep_mask.shape[0] != self.num_gaussians:
            raise ValueError(
                f"keep_mask must have shape [{self.num_gaussians}], got {tuple(keep_mask.shape)}."
            )
        updated: Dict[str, nn.Parameter] = {}
        for group in self.optimizer.param_groups:
            name = group["name"]
            if name not in self.PARAM_ATTR_MAP:
                continue
            updated[name] = self._update_optimizer_tensor(
                group, group["params"][0], mode="prune", keep_mask=keep_mask
            )
        self._validate_parameter_consistency()
        return updated

    def _build_metadata_config(self) -> Dict[str, Any]:
        return {
            "feat_dim": self.feat_dim,
            "feat_init_std": self.feat_init_std,
            "scale_xyz_lr_by_extent": self.scale_xyz_lr_by_extent,
            "octree_depth": self.octree_depth,
            "octree_code_dim": self.octree_code_dim,
            "octree_embedding_dim": self.octree_embedding_dim,
            "pos_enc_dim": self.octree_embedding_dim,
            "augmented_feature_dim": self.augmented_feature_dim,
            "mlp_hidden_dim": self.mlp_hidden_dim,
            "octree_hidden_dim": self.octree_hidden_dim,
            "mlp_num_layers": self.mlp_num_layers,
            "pos_encoding_mode": self.pos_encoding_mode,
            "positional_encoding": self.positional_encoding,
            "aabb_update_mode": self.aabb_update_mode,
            "aabb_oob_policy": self.aabb_oob_policy,
        }

    def capture(self, iteration: Optional[int] = None) -> Dict[str, Any]:
        """Serialize versioned Abstract Gaussian state, 5 decoder MLPs, scheduler, and optimizer state."""
        self._validate_parameter_consistency()
        iter_to_save = self.current_iteration if iteration is None else int(iteration)
        opt_state_cpu = None
        if self.optimizer is not None:
            raw_opt = self.optimizer.state_dict()
            opt_state_cpu = {
                "state": {
                    k: {
                        sk: (sv.detach().cpu().clone() if torch.is_tensor(sv) else sv)
                        for sk, sv in sdict.items()
                    }
                    for k, sdict in raw_opt["state"].items()
                },
                "param_groups": [dict(g) for g in raw_opt["param_groups"]],
            }
        return {
            "format_name": self.FORMAT_NAME,
            "format_version": self.FORMAT_VERSION,
            "decoder_version": self.DECODER_VERSION,
            "representation": self.REPRESENTATION_NAME,
            "iteration": iter_to_save,
            "config": self._build_metadata_config(),
            "lr_configs": {k: dict(v) for k, v in self._lr_configs.items()},
            "optimizer_hyperparams": {
                "type": "Adam",
                "eps": 1e-15,
                "betas": (0.9, 0.999),
                "weight_decay": 0.0,
            },
            "params": {
                "xyz": self._xyz.detach().cpu().clone(),
                "feature": self._feature.detach().cpu().clone(),
                "scaling_controller": self._scaling_controller.detach().cpu().clone(),
            },
            "mlp_state_dicts": {
                name: {k: v.detach().cpu().clone() for k, v in getattr(self, name).state_dict().items()}
                for name in self.MLP_ATTR_NAMES
            },
            "optimizer": opt_state_cpu,
            "spatial_lr_scale": self.spatial_lr_scale,
            "aabb": (self._aabb.to_dict() if self._aabb is not None else None),
        }

    def restore(
        self,
        model_state: Any,
        training_args: Any = None,
        strict_depth: bool = False,
    ) -> int:
        """Validate and restore Abstract Gaussian state, 5 decoder MLPs, scheduler, and optimizer."""
        if not isinstance(model_state, dict):
            raise ValueError(
                "Invalid checkpoint format: expected Smol-GS dict checkpoint, "
                f"got {type(model_state).__name__} (legacy HAC++ tuple checkpoints are rejected)."
            )
        if model_state.get("format_name") != self.FORMAT_NAME:
            raise ValueError(
                f"Unsupported checkpoint format_name: {model_state.get('format_name')!r}. "
                f"Expected {self.FORMAT_NAME!r}."
            )
        version = model_state.get("format_version")
        if version == 2:
            raise ValueError(
                "Incompatible checkpoint format_version=2 (Step 2 temporary 12-dim 4-MLP decoder): "
                "cannot silently load into Step 3 formal 20-dim 5-MLP decoder (format_version=3)."
            )
        if version != self.FORMAT_VERSION:
            raise ValueError(
                f"Unsupported checkpoint format_version: {version!r}. "
                f"Expected {self.FORMAT_VERSION}."
            )
        dec_ver = model_state.get("decoder_version")
        if dec_ver is not None and dec_ver != self.DECODER_VERSION:
            raise ValueError(
                f"Incompatible decoder_version: {dec_ver!r}. Expected {self.DECODER_VERSION!r}."
            )

        params = model_state.get("params")
        mlp_states = model_state.get("mlp_state_dicts")
        cfg = model_state.get("config", {})
        if not isinstance(params, dict) or not {"xyz", "feature", "scaling_controller"}.issubset(params.keys()):
            raise ValueError("Checkpoint missing required 'params' keys: xyz, feature, scaling_controller.")
        if not isinstance(mlp_states, dict) or not set(self.MLP_ATTR_NAMES).issubset(mlp_states.keys()):
            raise ValueError(f"Checkpoint missing required 'mlp_state_dicts' keys: {self.MLP_ATTR_NAMES}.")

        new_feat_dim = int(cfg.get("feat_dim", params["feature"].shape[1]))
        new_octree_depth = int(cfg.get("octree_depth", self.octree_depth))
        if strict_depth and new_octree_depth != self.octree_depth:
            raise ValueError(
                f"Checkpoint octree_depth ({new_octree_depth}) does not match "
                f"expected model octree_depth ({self.octree_depth})."
            )
        new_octree_embedding_dim = int(
            cfg.get("octree_embedding_dim", cfg.get("pos_enc_dim", self.octree_embedding_dim))
        )
        new_hidden_dim = int(cfg.get("mlp_hidden_dim", self.mlp_hidden_dim))
        new_octree_hidden_dim = int(cfg.get("octree_hidden_dim", self.octree_hidden_dim))
        new_num_layers = int(cfg.get("mlp_num_layers", self.mlp_num_layers))
        rebuild_mlps = (
            new_feat_dim != self.feat_dim
            or new_octree_depth != self.octree_depth
            or new_octree_embedding_dim != self.octree_embedding_dim
            or new_hidden_dim != self.mlp_hidden_dim
            or new_octree_hidden_dim != self.octree_hidden_dim
            or new_num_layers != self.mlp_num_layers
        )

        self.feat_dim = new_feat_dim
        self.feat_init_std = float(cfg.get("feat_init_std", self.feat_init_std))
        self.scale_xyz_lr_by_extent = bool(cfg.get("scale_xyz_lr_by_extent", self.scale_xyz_lr_by_extent))
        self.octree_depth = new_octree_depth
        self.octree_embedding_dim = new_octree_embedding_dim
        self.mlp_hidden_dim = new_hidden_dim
        self.octree_hidden_dim = new_octree_hidden_dim
        self.mlp_num_layers = new_num_layers
        raw_pe_cfg = cfg.get("positional_encoding", cfg.get("pos_encoding_mode", self.pos_encoding_mode))
        self.pos_encoding_mode = normalize_pos_encoding_mode(str(raw_pe_cfg))
        self.aabb_update_mode = str(cfg.get("aabb_update_mode", self.aabb_update_mode))
        self.aabb_oob_policy = str(cfg.get("aabb_oob_policy", self.aabb_oob_policy))
        self.spatial_lr_scale = float(model_state.get("spatial_lr_scale", 1.0))

        if rebuild_mlps:
            self._init_decoder_mlps()

        for name in self.MLP_ATTR_NAMES:
            getattr(self, name).load_state_dict(mlp_states[name], strict=True)

        self._xyz = nn.Parameter(params["xyz"].to(device=self.device, dtype=torch.float32).requires_grad_(True))
        self._feature = nn.Parameter(
            params["feature"].to(device=self.device, dtype=torch.float32).requires_grad_(True)
        )
        self._scaling_controller = nn.Parameter(
            params["scaling_controller"].to(device=self.device, dtype=torch.float32).requires_grad_(True)
        )
        self._validate_parameter_consistency()

        aabb_payload = model_state.get("aabb")
        if aabb_payload is not None:
            restored_aabb = SmolAABB.from_dict(aabb_payload, device=self.device)
            validate_geometry_metadata(
                restored_aabb,
                depth=self.octree_depth,
                expected_mlp_oct_in_dim=self.octree_code_dim,
            )
            self._aabb = restored_aabb
        elif self.num_gaussians > 0:
            self._aabb = compute_aabb(
                self._xyz.detach(),
                depth=self.octree_depth,
                is_frozen=(self.aabb_update_mode == "frozen"),
            )
        else:
            self._aabb = None

        restored_iter = int(model_state.get("iteration", 0))
        saved_lr_configs = model_state.get("lr_configs")
        opt_dict = model_state.get("optimizer")
        if training_args is not None or opt_dict is not None or saved_lr_configs:
            self.training_setup(training_args)
            if training_args is None and isinstance(saved_lr_configs, dict) and set(saved_lr_configs.keys()) == set(self._lr_configs.keys()):
                self._lr_configs = {k: dict(v) for k, v in saved_lr_configs.items()}
                self._lr_schedulers = {
                    name: get_expon_lr_func(
                        lr_init=cfg_item["lr_init"],
                        lr_final=cfg_item["lr_final"],
                        lr_delay_steps=0,
                        lr_delay_mult=1.0,
                        max_steps=cfg_item["max_steps"],
                    )
                    for name, cfg_item in self._lr_configs.items()
                }
            if opt_dict is not None:
                self.optimizer.load_state_dict(opt_dict)
                for p, state in self.optimizer.state.items():
                    for k, v in list(state.items()):
                        if torch.is_tensor(v):
                            state[k] = v.to(device=p.device)
                self.verify_optimizer_registration()
            self.update_learning_rate(restored_iter)
        else:
            self.current_iteration = restored_iter

        return restored_iter

    def save_checkpoint(self, path: str, iteration: Optional[int] = None) -> None:
        parent = os.path.dirname(path)
        if parent:
            mkdir_p(parent)
        torch.save(self.capture(iteration=iteration), path)

    def load_checkpoint(self, path: str, training_args: Any = None) -> int:
        state = torch.load(path, map_location="cpu")
        return self.restore(state, training_args=training_args)

    def save_mlp_checkpoints(self, path: str) -> None:
        parent = os.path.dirname(path)
        if parent:
            mkdir_p(parent)
        payload = {
            "format_name": self.FORMAT_NAME,
            "format_version": self.FORMAT_VERSION,
            "decoder_version": self.DECODER_VERSION,
            "config": self._build_metadata_config(),
        }
        for name in self.MLP_ATTR_NAMES:
            payload[name] = {k: v.detach().cpu().clone() for k, v in getattr(self, name).state_dict().items()}
        torch.save(payload, path)

    def load_mlp_checkpoints(self, path: str) -> None:
        payload = torch.load(path, map_location="cpu")
        if not isinstance(payload, dict) or payload.get("format_name") != self.FORMAT_NAME:
            raise ValueError(f"Rejected non-Smol-GS MLP checkpoint at {path}.")
        version = payload.get("format_version")
        if version == 2:
            raise ValueError(
                f"Incompatible MLP checkpoint format_version=2 (Step 2 temporary 12-dim 4-MLP) at {path}: "
                "cannot silently load into Step 3 formal 20-dim 5-MLP decoder (format_version=3)."
            )
        if version != self.FORMAT_VERSION:
            raise ValueError(
                f"Incompatible MLP checkpoint format_version: {version!r}. Expected {self.FORMAT_VERSION}."
            )
        dec_ver = payload.get("decoder_version")
        if dec_ver is not None and dec_ver != self.DECODER_VERSION:
            raise ValueError(
                f"Incompatible MLP decoder_version: {dec_ver!r}. Expected {self.DECODER_VERSION!r}."
            )
        cfg = payload.get("config", {})
        if (
            int(cfg.get("feat_dim", -1)) != self.feat_dim
            or int(cfg.get("octree_depth", -1)) != self.octree_depth
            or int(cfg.get("octree_embedding_dim", -1)) != self.octree_embedding_dim
            or int(cfg.get("mlp_hidden_dim", -1)) != self.mlp_hidden_dim
            or int(cfg.get("octree_hidden_dim", -1)) != self.octree_hidden_dim
            or int(cfg.get("mlp_num_layers", -1)) != self.mlp_num_layers
        ):
            raise ValueError(f"MLP architecture config mismatch when loading {path}: {cfg}.")
        for name in self.MLP_ATTR_NAMES:
            if name not in payload:
                raise ValueError(f"MLP checkpoint at {path} missing required state_dict '{name}'.")
            getattr(self, name).load_state_dict(payload[name], strict=True)

    def construct_list_of_abstract_attributes(self) -> List[str]:
        attrs = ["x", "y", "z"]
        attrs.extend([f"f_abstract_{i}" for i in range(self.feat_dim)])
        attrs.extend([f"scale_ctrl_{i}" for i in range(3)])
        return attrs

    def save_abstract_ply(self, path: str) -> None:
        """Save internal Abstract Gaussian PLY (distinct from standard 3DGS & HAC++ PLY)."""
        self._validate_parameter_consistency()
        parent = os.path.dirname(path)
        if parent:
            mkdir_p(parent)

        xyz = self._xyz.detach().cpu().numpy().astype(np.float32)
        feature = self._feature.detach().cpu().numpy().astype(np.float32)
        scale_ctrl = self._scaling_controller.detach().cpu().numpy().astype(np.float32)

        attr_names = self.construct_list_of_abstract_attributes()
        dtype_full = [(name, "f4") for name in attr_names]
        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, feature, scale_ctrl), axis=1)
        elements[:] = list(map(tuple, attributes))

        el = PlyElement.describe(elements, "vertex")
        comments = [
            f"format={self.FORMAT_NAME}",
            f"version={self.FORMAT_VERSION}",
            f"feat_dim={self.feat_dim}",
            "note=internal_abstract_gaussian_not_standard_3dgs_ply",
        ]
        PlyData([el], comments=comments).write(path)

    def save_ply(self, path: str) -> None:
        # [COMPATIBILITY-ONLY] Alias for unified Scene.save() interface.
        self.save_abstract_ply(path)

    def load_abstract_ply(self, path: str) -> None:
        """Load internal Abstract Gaussian PLY, rejecting legacy HAC++ and 3DGS PLY files."""
        plydata = PlyData.read(path)
        if "vertex" not in plydata:
            raise ValueError(f"PLY file {path} missing 'vertex' element.")

        vertex = plydata["vertex"]
        prop_names = [p.name for p in vertex.properties]

        for prop in prop_names:
            if prop.startswith(self.LEGACY_PLY_PREFIXES):
                raise ValueError(
                    f"Rejected legacy HAC++/3DGS PLY property '{prop}' in {path}."
                )

        comments = getattr(plydata, "comments", []) or []
        expected_tag = f"format={self.FORMAT_NAME}"
        if not any(expected_tag in c for c in comments):
            raise ValueError(
                f"PLY file {path} is missing internal Abstract Gaussian tag '{expected_tag}'."
            )

        for req in ("x", "y", "z", "scale_ctrl_0", "scale_ctrl_1", "scale_ctrl_2"):
            if req not in prop_names:
                raise ValueError(f"PLY file {path} missing required property '{req}'.")

        feat_names = sorted(
            [p for p in prop_names if p.startswith("f_abstract_")],
            key=lambda s: int(s.split("_")[-1]),
        )
        if not feat_names:
            raise ValueError(f"PLY file {path} missing 'f_abstract_*' properties.")

        xyz = np.stack(
            [np.asarray(vertex["x"]), np.asarray(vertex["y"]), np.asarray(vertex["z"])],
            axis=1,
        ).astype(np.float32)
        feature = np.stack([np.asarray(vertex[name]) for name in feat_names], axis=1).astype(np.float32)
        scale_ctrl = np.stack(
            [
                np.asarray(vertex["scale_ctrl_0"]),
                np.asarray(vertex["scale_ctrl_1"]),
                np.asarray(vertex["scale_ctrl_2"]),
            ],
            axis=1,
        ).astype(np.float32)

        self.feat_dim = len(feat_names)
        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float32, device=self.device).requires_grad_(True))
        self._feature = nn.Parameter(
            torch.tensor(feature, dtype=torch.float32, device=self.device).requires_grad_(True)
        )
        self._scaling_controller = nn.Parameter(
            torch.tensor(scale_ctrl, dtype=torch.float32, device=self.device).requires_grad_(True)
        )
        self._validate_parameter_consistency()
        self._aabb = compute_aabb(
            self._xyz.detach(),
            depth=self.octree_depth,
            is_frozen=(self.aabb_update_mode == "frozen"),
        )

    @torch.no_grad()
    def create_geometry_snapshot(
        self,
        depth: Optional[int] = None,
        policy: str = "first",
        aabb: Optional[SmolAABB] = None,
        out_of_bounds: str = "raise",
        validate_inputs: bool = True,
    ) -> SmolGeometrySnapshot:
        """Create a non-destructive Morton-sorted, voxel-deduplicated geometry snapshot.

        Does NOT modify self._xyz, self._feature, self._scaling_controller,
        self.num_gaussians, or self.optimizer.state.
        """
        return build_geometry_compression_snapshot(
            model=self,
            depth=depth,
            policy=policy,
            aabb=aabb,
            out_of_bounds=out_of_bounds,
            validate_inputs=validate_inputs,
        )

    def load_ply_sparse_gaussian(self, path: str) -> None:
        # [COMPATIBILITY-ONLY] Alias for unified Scene loading interface.
        self.load_abstract_ply(path)
