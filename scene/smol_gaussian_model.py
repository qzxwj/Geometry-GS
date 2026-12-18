#
# Smol-GS Abstract Gaussian Parameter Representation & Formal Attribute Decoder (Step 3.4)
#
# Implements the independent Abstract Gaussian data representation
# (_xyz, _feature, _scaling_controller), wraps the formal five-MLP
# SmolAttributeDecoder (Smol-GS v3 Sec. 3.2-3.3 & Appendix A.4 Table A6),
# and manages parameters, optimizer registration (8 groups), and serialization.
#

import math
import os
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from plyfile import PlyData, PlyElement
from simple_knn._C import distCUDA2
from torch import nn

from scene.smol_attribute_decoder import SmolAttributeDecoder, normalize_quaternions_safe
from utils.general_utils import get_expon_lr_func
from utils.graphics_utils import BasicPointCloud
from utils.smol_dedup import SmolGeometrySnapshot, build_geometry_compression_snapshot, deduplicate_voxels
from utils.smol_entropy_model import (
    EntropyParameters,
    SmolEntropyContextConfig,
    SmolEntropyContextModel,
    SmolProbabilityMLPConfig,
)
from utils.smol_geometry import (
    SmolAABB,
    compute_aabb,
    dequantize_xyz,
    morton_to_binary,
    validate_geometry_metadata,
    xyz_to_octree_binary_code,
)
from utils.smol_quantization import (
    DEFAULT_CANONICAL_MAX_ANISO_RATIO,
    DEFAULT_ROTATION_CANON_DOMAIN,
    DEFAULT_ROTATION_PARAM_MODE,
    DEFAULT_SCALE_PARAM_MODE,
    activate_explicit_rotation,
    activate_quantized_scaling_controller,
    project_canonical_scale_raw,
    regularize_rotation_to_v_rp,
    validate_rotation_param_mode,
    validate_scale_param_mode,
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
    ENTROPY_GROUP_NAMES = ("hash", "mlp_h")
    ADC_BUFFER_SPECS: Tuple[Tuple[str, int, torch.dtype], ...] = (
        ("grad_accum", 1, torch.float32),
        ("grad_count", 1, torch.int64),
        ("opacity_accum", 1, torch.float32),
        ("opacity_count", 1, torch.int64),
        ("visibility_count", 1, torch.int64),
        ("consecutive_invisible_steps", 1, torch.int64),
        ("observation_steps", 1, torch.int64),
        ("last_visible_iter", 1, torch.int64),
        ("created_iter", 1, torch.int64),
    )
    ADC_COUNT_BUFFERS = (
        "grad_count",
        "opacity_count",
        "visibility_count",
        "consecutive_invisible_steps",
        "observation_steps",
        "created_iter",
    )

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
        octree_input_centered: bool = False,
        mlp_oct_bias_init: Optional[float] = None,
        mlp_oct_activation: str = "relu",
        mlp_oct_leaky_slope: float = 0.01,
        use_mlp_scaling: bool = True,
        use_explicit_rotation: bool = False,
        rotation_param_mode: str = DEFAULT_ROTATION_PARAM_MODE,
        scale_param_mode: str = DEFAULT_SCALE_PARAM_MODE,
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
        self.octree_input_centered = bool(octree_input_centered)
        self.mlp_oct_bias_init = (
            None if mlp_oct_bias_init is None else float(mlp_oct_bias_init)
        )
        self.mlp_oct_activation = str(mlp_oct_activation)
        self.mlp_oct_leaky_slope = float(mlp_oct_leaky_slope)
        self.use_mlp_scaling = bool(use_mlp_scaling)
        self.use_explicit_rotation = bool(use_explicit_rotation)
        self.rotation_param_mode = validate_rotation_param_mode(rotation_param_mode)
        self.scale_param_mode = validate_scale_param_mode(scale_param_mode)
        self.device = torch.device(device)
        self._aabb: Optional[SmolAABB] = None

        # Core learnable parameters (empty until create_from_pcd / load / restore)
        self._xyz = torch.empty(0, 3, dtype=torch.float32, device=self.device)
        self.device = self._xyz.device  # Resolve generic 'cuda' to concrete index (e.g., cuda:0)
        self._feature = torch.empty(0, self.feat_dim, dtype=torch.float32, device=self.device)
        self._scaling_controller = torch.empty(0, 3, dtype=torch.float32, device=self.device)
        self._explicit_rotation: Optional[torch.Tensor] = (
            torch.empty(0, self.explicit_rotation_dim, dtype=torch.float32, device=self.device)
            if self.use_explicit_rotation
            else None
        )

        # Engineering assumption (Step 2.2 / Step 3.2): store scaling_controller in
        # log-space and apply exp() so the size bound s > 0 holds strictly in Eq. (3).
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log
        self.rotation_activation = torch.nn.functional.normalize

        self._init_decoder_mlps()
        self.entropy_context: Optional[SmolEntropyContextModel] = None

        self.optimizer: Optional[torch.optim.Adam] = None
        self._lr_schedulers: Dict[str, Any] = {}
        self._lr_configs: Dict[str, Dict[str, Any]] = {}
        self.current_iteration: int = 0
        self.spatial_lr_scale: float = 1.0

        # Geometry cache tracking and per-Gaussian ADC/ID state (Step 5.3)
        self._geometry_cache_valid: bool = False
        self._geometry_cache_version: int = 0
        self._cached_morton_codes: Optional[torch.Tensor] = None
        self._cached_octree_code: Optional[torch.Tensor] = None
        self.geometry_committed: bool = False
        self.xyz_frozen: bool = False
        self._committed_voxel_indices: Optional[torch.Tensor] = None
        self._committed_morton_codes: Optional[torch.Tensor] = None
        self._committed_octree_code: Optional[torch.Tensor] = None
        self._geometry_commit_metadata: Optional[Dict[str, Any]] = None
        self._id_to_row_cache: Optional[Dict[int, int]] = None
        self._next_gaussian_id: int = 0
        self.init_adc_state(0)

    @property
    def explicit_rotation_dim(self) -> int:
        return 3 if self.rotation_param_mode == "rodrigues_rp" else 4

    def _init_decoder_mlps(self) -> None:
        self.attribute_decoder = SmolAttributeDecoder(
            feature_dim=self.feat_dim,
            octree_depth=self.octree_depth,
            octree_embedding_dim=self.octree_embedding_dim,
            attribute_hidden_dim=self.mlp_hidden_dim,
            octree_hidden_dim=self.octree_hidden_dim,
            mlp_num_layers=self.mlp_num_layers,
            octree_input_centered=self.octree_input_centered,
            mlp_oct_bias_init=self.mlp_oct_bias_init,
            mlp_oct_activation=self.mlp_oct_activation,
            mlp_oct_leaky_slope=self.mlp_oct_leaky_slope,
            use_mlp_scaling=self.use_mlp_scaling,
            use_mlp_rotation=not self.use_explicit_rotation,
            explicit_rotation_mode=self.rotation_param_mode,
        ).to(self.device)

    @property
    def active_param_attr_map(self) -> Dict[str, str]:
        mapping = dict(self.PARAM_ATTR_MAP)
        if self.use_explicit_rotation:
            mapping["explicit_rotation"] = "_explicit_rotation"
        return mapping

    @property
    def active_mlp_names(self) -> Tuple[str, ...]:
        return self.attribute_decoder.active_mlp_names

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
    def mlp_rotation(self) -> Optional[nn.Module]:
        return self.attribute_decoder.mlp_rotation

    @property
    def mlp_scaling(self) -> Optional[nn.Module]:
        return self.attribute_decoder.mlp_scaling

    @property
    def mlp_oct(self) -> nn.Module:
        return self.attribute_decoder.mlp_oct

    @property
    def has_entropy_context(self) -> bool:
        return self.entropy_context is not None

    @property
    def hash_grid(self) -> Optional[nn.Module]:
        return None if self.entropy_context is None else self.entropy_context.hash_grid

    @property
    def mlp_h(self) -> Optional[nn.Module]:
        return None if self.entropy_context is None else self.entropy_context.mlp_h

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

        if (
            self.geometry_committed
            and aabb is None
            and self._committed_octree_code is not None
        ):
            self._geometry_cache_valid = True
            if not return_details:
                return self._committed_octree_code
            return {
                "octree_code": self._committed_octree_code,
                "voxel_indices": self._committed_voxel_indices,
                "morton_codes": self._committed_morton_codes,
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
        self._geometry_cache_valid = True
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

    def activate_scaling_raw(
        self,
        raw_scaling: torch.Tensor,
        clamp_deltas_nonneg: bool = True,
        check_finite: bool = False,
    ) -> torch.Tensor:
        """Convert raw stored scaling parameters into physical positive 3D scales [N, 3]."""
        return activate_quantized_scaling_controller(
            raw_scaling,
            check_finite=bool(check_finite),
            scale_param_mode=self.scale_param_mode,
            clamp_deltas_nonneg=bool(clamp_deltas_nonneg),
        )

    @property
    def get_scaling_controller(self) -> torch.Tensor:
        return self.activate_scaling_raw(
            self._scaling_controller,
            clamp_deltas_nonneg=True,
            check_finite=False,
        )

    @property
    def get_scaling_controller_raw(self) -> torch.Tensor:
        return self._scaling_controller

    @property
    def get_rotation_raw(self) -> Optional[torch.Tensor]:
        return self._explicit_rotation

    @property
    def get_rotation(self) -> Optional[torch.Tensor]:
        if self._explicit_rotation is None:
            return None
        return activate_explicit_rotation(
            self._explicit_rotation,
            rotation_param_mode=self.rotation_param_mode,
            eps=self.attribute_decoder.quat_eps,
        )

    @torch.no_grad()
    def convert_explicit_rotation_to_rodrigues(
        self,
        canon_domain: str = DEFAULT_ROTATION_CANON_DOMAIN,
    ) -> Dict[str, Any]:
        """One-shot exact Sigma-invariant transition (Scheme A): quat [N,4] -> Classical RP v_rp [N,3] in [-1,1]^3.

        Rebinds optimizer param groups cleanly and resets Adam moments for mutated geometry tensors.
        """
        if not self.use_explicit_rotation or self._explicit_rotation is None:
            raise RuntimeError(
                "convert_explicit_rotation_to_rodrigues requires use_explicit_rotation=True."
            )
        if self.rotation_param_mode == "rodrigues_rp":
            return {
                "already_rodrigues": True,
                "canon_domain": str(canon_domain),
                "num_gaussians": int(self.num_gaussians),
            }
        if self.scale_param_mode != "unordered_log" and canon_domain == "o24":
            raise ValueError(
                f"canon_domain='o24' requires scale_param_mode='unordered_log', got {self.scale_param_mode!r}."
            )

        v_rp, new_log_s = regularize_rotation_to_v_rp(
            raw_quat=self._explicit_rotation.detach(),
            log_scales=self._scaling_controller.detach(),
            canon_domain=canon_domain,
        )
        new_rot_param = nn.Parameter(v_rp.to(device=self.device, dtype=torch.float32).requires_grad_(True))
        self.rotation_param_mode = "rodrigues_rp"
        self.attribute_decoder.explicit_rotation_mode = "rodrigues_rp"

        if self.optimizer is not None:
            for group in self.optimizer.param_groups:
                if group.get("name") == "explicit_rotation":
                    old_param = group["params"][0]
                    if old_param in self.optimizer.state:
                        del self.optimizer.state[old_param]
                    group["params"][0] = new_rot_param
                    break
        self._explicit_rotation = new_rot_param

        if canon_domain == "o24":
            if self.optimizer is not None:
                self.replace_tensor_to_optimizer(
                    new_log_s.to(device=self.device, dtype=torch.float32),
                    "scaling_controller",
                )
            else:
                self._scaling_controller = nn.Parameter(
                    new_log_s.to(device=self.device, dtype=torch.float32).requires_grad_(True)
                )

        self.validate_dynamic_state(check_optimizer=(self.optimizer is not None))
        return {
            "already_rodrigues": False,
            "canon_domain": str(canon_domain),
            "num_gaussians": int(self.num_gaussians),
            "v_rp_max_abs": float(v_rp.abs().max().item()) if v_rp.numel() > 0 else 0.0,
        }

    @torch.no_grad()
    def recanonicalize_rodrigues_o24(
        self,
        canon_domain: str = DEFAULT_ROTATION_CANON_DOMAIN,
    ) -> Dict[str, Any]:
        """Exact Sigma-invariant O24 re-canonicalization for existing Classical RP v_rp + log_scales.

        Restores strict descending axis order (s0 >= s1 >= s2) and v_rp in [-1, 1]^3 at Stage 5 entry
        without altering any rendered 3D Gaussian covariance matrix Sigma = R diag(s^2) R^T.
        """
        if not self.use_explicit_rotation or self._explicit_rotation is None:
            return {"applied": False, "reason": "no_explicit_rotation"}
        if self.rotation_param_mode != "rodrigues_rp":
            return {"applied": False, "reason": f"mode={self.rotation_param_mode}"}
        if self.scale_param_mode != "unordered_log" and canon_domain == "o24":
            return {"applied": False, "reason": f"scale_mode={self.scale_param_mode}"}

        from utils.smol_quantization import v_rp_to_quaternion

        old_s = self._scaling_controller.detach()
        old_r = self._explicit_rotation.detach()
        pct_unordered_before = float(
            (~((old_s[:, 0] >= old_s[:, 1]) & (old_s[:, 1] >= old_s[:, 2]))).float().mean().item() * 100.0
        ) if old_s.shape[0] > 0 else 0.0
        pct_oob_before = float(
            (old_r.abs().max(dim=-1).values > 1.0).float().mean().item() * 100.0
        ) if old_r.shape[0] > 0 else 0.0

        q_unit = v_rp_to_quaternion(old_r)
        new_v_rp, new_log_s = regularize_rotation_to_v_rp(
            raw_quat=q_unit,
            log_scales=old_s,
            canon_domain=canon_domain,
        )
        if self.optimizer is not None:
            self.replace_tensor_to_optimizer(
                new_v_rp.to(device=self.device, dtype=torch.float32),
                "explicit_rotation",
            )
            if canon_domain == "o24":
                self.replace_tensor_to_optimizer(
                    new_log_s.to(device=self.device, dtype=torch.float32),
                    "scaling_controller",
                )
        else:
            self._explicit_rotation = nn.Parameter(
                new_v_rp.to(device=self.device, dtype=torch.float32).requires_grad_(True)
            )
            if canon_domain == "o24":
                self._scaling_controller = nn.Parameter(
                    new_log_s.to(device=self.device, dtype=torch.float32).requires_grad_(True)
                )

        self.validate_dynamic_state(check_optimizer=(self.optimizer is not None))
        return {
            "applied": True,
            "canon_domain": str(canon_domain),
            "num_gaussians": int(self.num_gaussians),
            "pct_unordered_before": pct_unordered_before,
            "pct_v_rp_oob_before": pct_oob_before,
            "v_rp_max_abs_after": float(new_v_rp.abs().max().item()) if new_v_rp.numel() > 0 else 0.0,
        }

    @property
    def get_opacity_mlp(self) -> nn.Module:
        return self.attribute_decoder.mlp_opacity

    @property
    def get_color_mlp(self) -> nn.Module:
        return self.attribute_decoder.mlp_color

    @property
    def get_rotation_mlp(self) -> Optional[nn.Module]:
        return self.attribute_decoder.mlp_rotation

    @property
    def get_scaling_mlp(self) -> Optional[nn.Module]:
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
        if self.use_explicit_rotation:
            expected_shapes["_explicit_rotation"] = (n_pts, self.explicit_rotation_dim)
        for attr_name, expected in expected_shapes.items():
            tensor = getattr(self, attr_name)
            if tensor is None:
                raise ValueError(f"{attr_name} must not be None when expected shape is {expected}.")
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
        init_radius = torch.sqrt(dist2)
        if not self.use_mlp_scaling:
            # Match Smol-GS baseline's initial rendered physical radius r0 * sigmoid(0) = 0.5 * r0
            # when MLP_s is removed, preserving Stage 2 densification dynamics across scenes.
            init_radius = 0.5 * init_radius
        log_r0 = self.scaling_inverse_activation(init_radius).unsqueeze(-1)
        if self.scale_param_mode == "canonical_ordered":
            zeros_delta = torch.zeros((num_pts, 2), dtype=torch.float32, device=self.device)
            scale_ctrl = torch.cat([log_r0, zeros_delta], dim=-1)
        else:
            scale_ctrl = log_r0.repeat(1, 3)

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
        if self.use_explicit_rotation:
            if self.rotation_param_mode == "rodrigues_rp":
                rots = torch.zeros((num_pts, 3), dtype=torch.float32, device=self.device)
            else:
                rots = torch.zeros((num_pts, 4), dtype=torch.float32, device=self.device)
                rots[:, 0] = 1.0
            self._explicit_rotation = nn.Parameter(rots.requires_grad_(True))
        else:
            self._explicit_rotation = None
        self._validate_parameter_consistency()
        self._aabb = compute_aabb(
            self._xyz.detach(),
            depth=self.octree_depth,
            is_frozen=(self.aabb_update_mode == "frozen"),
        )
        self.init_adc_state(num_pts)
        self.invalidate_geometry_cache(refresh_aabb=False)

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

        rot_init = float(getattr(training_args, "smol_rotation_lr_init", 0.002))
        rot_final = float(getattr(training_args, "smol_rotation_lr_final", 0.001))
        rot_max_steps = int(getattr(training_args, "smol_rotation_lr_max_steps", 30_000))

        mlp_max_steps = int(getattr(training_args, "smol_mlp_lr_max_steps", 30_000))

        configs = {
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
        }
        if self.use_explicit_rotation:
            configs["explicit_rotation"] = {
                "lr_init": rot_init,
                "lr_final": rot_final,
                "max_steps": rot_max_steps,
            }
        else:
            configs["mlp_rotation"] = {
                "lr_init": float(getattr(training_args, "smol_mlp_rotation_lr_init", 0.004)),
                "lr_final": float(getattr(training_args, "smol_mlp_rotation_lr_final", 0.004)),
                "max_steps": mlp_max_steps,
            }
        if self.use_mlp_scaling:
            configs["mlp_scaling"] = {
                "lr_init": float(getattr(training_args, "smol_mlp_scaling_lr_init", 0.004)),
                "lr_final": float(getattr(training_args, "smol_mlp_scaling_lr_final", 0.004)),
                "max_steps": mlp_max_steps,
            }
        configs["mlp_oct"] = {
            "lr_init": float(getattr(training_args, "smol_mlp_oct_lr_init", 0.008)),
            "lr_final": float(getattr(training_args, "smol_mlp_oct_lr_final", 0.008)),
            "max_steps": mlp_max_steps,
        }
        return configs

    @staticmethod
    def _build_lr_scheduler(cfg: Dict[str, Any]):
        base_fn = get_expon_lr_func(
            lr_init=float(cfg["lr_init"]),
            lr_final=float(cfg["lr_final"]),
            lr_delay_steps=0,
            lr_delay_mult=1.0,
            max_steps=int(cfg["max_steps"]),
        )
        if cfg.get("clock") == "local":
            start_step = int(cfg.get("start_step", 0))
            return lambda step, _fn=base_fn, _start=start_step: _fn(max(0, int(step) - _start))
        return base_fn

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
        ]
        if self.use_explicit_rotation:
            assert self._explicit_rotation is not None
            param_groups.append(
                {
                    "params": [self._explicit_rotation],
                    "lr": lr_configs["explicit_rotation"]["lr_init"],
                    "name": "explicit_rotation",
                }
            )
        else:
            assert self.mlp_rotation is not None
            param_groups.append(
                {
                    "params": list(self.mlp_rotation.parameters()),
                    "lr": lr_configs["mlp_rotation"]["lr_init"],
                    "name": "mlp_rotation",
                }
            )
        if self.use_mlp_scaling:
            assert self.mlp_scaling is not None
            param_groups.append(
                {
                    "params": list(self.mlp_scaling.parameters()),
                    "lr": lr_configs["mlp_scaling"]["lr_init"],
                    "name": "mlp_scaling",
                }
            )
        param_groups.append(
            {
                "params": list(self.mlp_oct.parameters()),
                "lr": lr_configs["mlp_oct"]["lr_init"],
                "name": "mlp_oct",
            }
        )

        if self.entropy_context is not None:
            ec_groups, ec_lr_configs = self.entropy_context.build_optimizer_param_groups_and_lr_configs()
            param_groups.extend(ec_groups)
            lr_configs.update(ec_lr_configs)

        self.optimizer = torch.optim.Adam(param_groups, lr=0.0, eps=1e-15)
        self._lr_configs = {name: dict(cfg) for name, cfg in lr_configs.items()}
        self.current_iteration = 0
        self._lr_schedulers = {
            name: self._build_lr_scheduler(cfg)
            for name, cfg in lr_configs.items()
        }
        self.verify_optimizer_registration()

    def attach_entropy_context(
        self,
        config: Optional[SmolEntropyContextConfig] = None,
        init_hash_bound: bool = True,
        register_in_optimizer: bool = True,
        hash_bound: Optional[Any] = None,
    ) -> SmolEntropyContextModel:
        """Attach SmolEntropyContextModel (Hash Grid + MLP_h) and optionally register in optimizer."""
        if self.entropy_context is not None:
            raise RuntimeError("entropy_context is already attached to SmolGaussianModel.")

        resolved_cfg = (
            config
            if config is not None
            else SmolEntropyContextConfig(
                mlp_config=SmolProbabilityMLPConfig(feat_dim=self.feat_dim)
            )
        )
        if resolved_cfg.mlp_config.feat_dim != self.feat_dim:
            raise ValueError(
                f"Entropy context feat_dim ({resolved_cfg.mlp_config.feat_dim}) does not match "
                f"model feat_dim ({self.feat_dim})."
            )

        ctx = SmolEntropyContextModel(
            config=resolved_cfg,
            hash_bound=hash_bound,
            device=self.device,
        )
        if hash_bound is None and init_hash_bound and self.num_gaussians > 0:
            ctx.init_hash_bound_from_xyz(self._xyz.detach())

        self.entropy_context = ctx

        if register_in_optimizer and self.optimizer is not None:
            existing_names = {g.get("name") for g in self.optimizer.param_groups}
            ec_groups, ec_lr_configs = ctx.build_optimizer_param_groups_and_lr_configs()
            for pg in ec_groups:
                gname = pg["name"]
                if gname in existing_names:
                    raise RuntimeError(f"Optimizer already contains param group {gname!r}.")
                self.optimizer.add_param_group(pg)
            for name, cfg in ec_lr_configs.items():
                self._lr_configs[name] = dict(cfg)
                self._lr_schedulers[name] = self._build_lr_scheduler(cfg)
            self.update_learning_rate(self.current_iteration)
            self.verify_optimizer_registration()

        return ctx

    def predict_entropy_parameters(
        self,
        xyz: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> EntropyParameters:
        """Predict feature, log-scale, and rotation probability parameters + quantization steps."""
        if self.entropy_context is None:
            raise RuntimeError(
                "entropy_context is not attached. Call attach_entropy_context() first."
            )
        use_model_xyz = xyz is None
        target_xyz = self._xyz if use_model_xyz else xyz
        if "aabb" not in kwargs and self.aabb is not None:
            kwargs["aabb"] = self.aabb
        if (
            "morton_codes" not in kwargs
            and use_model_xyz
            and self.geometry_committed
            and self._committed_morton_codes is not None
        ):
            kwargs["morton_codes"] = self._committed_morton_codes
        return self.entropy_context.predict_entropy_parameters(target_xyz, **kwargs)

    def predict_hier_causal(
        self,
        xyz: Optional[torch.Tensor] = None,
        raw_scaling: Optional[torch.Tensor] = None,
        raw_rotation: Optional[torch.Tensor] = None,
        raw_feature: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Tuple[
        EntropyParameters,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """Causal 3-level hierarchical prediction + quantization for hier_qkv_geom."""
        if self.entropy_context is None:
            raise RuntimeError(
                "entropy_context is not attached. Call attach_entropy_context() first."
            )
        use_model_xyz = xyz is None
        target_xyz = self._xyz if use_model_xyz else xyz
        target_s = self.get_scaling_controller_raw if raw_scaling is None else raw_scaling
        target_r = (
            (self.get_rotation_raw if self.use_explicit_rotation else None)
            if raw_rotation is None
            else raw_rotation
        )
        target_f = self.get_feature if raw_feature is None else raw_feature
        if "aabb" not in kwargs and self.aabb is not None:
            kwargs["aabb"] = self.aabb
        if (
            "morton_codes" not in kwargs
            and use_model_xyz
            and self.geometry_committed
            and self._committed_morton_codes is not None
        ):
            kwargs["morton_codes"] = self._committed_morton_codes
        return self.entropy_context.predict_hier_causal(
            xyz=target_xyz,
            raw_scaling=target_s,
            raw_rotation=target_r,
            raw_feature=target_f,
            **kwargs,
        )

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
            if name in self.active_param_attr_map:
                if len(group["params"]) != 1:
                    raise AssertionError(f"Per-Gaussian group '{name}' must hold exactly 1 tensor.")
            elif name in self.active_mlp_names:
                if len(group["params"]) < 1:
                    raise AssertionError(f"Decoder group '{name}' must hold at least 1 tensor.")
            elif self.entropy_context is not None and name in self.ENTROPY_GROUP_NAMES:
                if len(group["params"]) < 1:
                    raise AssertionError(f"Entropy context group '{name}' must hold at least 1 tensor.")
            else:
                raise AssertionError(f"Unexpected optimizer param group: {name}")
            group_names.append(name)
            registered_ids.extend(id(p) for p in group["params"])

        if len(set(registered_ids)) != len(registered_ids):
            raise AssertionError("Duplicate parameter detected in optimizer param_groups.")

        model_param_ids = [
            id(p)
            for p in self.parameters()
            if p.requires_grad or (self.xyz_frozen and p is self._xyz)
        ]
        if set(model_param_ids) != set(registered_ids):
            raise AssertionError("Mismatch between trainable nn.Parameters and optimizer param_groups.")
        if self.xyz_frozen:
            if isinstance(self._xyz, nn.Parameter) and self._xyz.requires_grad:
                raise AssertionError("_xyz must have requires_grad=False when xyz_frozen=True.")
            if self._xyz.grad is not None:
                raise AssertionError("_xyz.grad must be None when xyz_frozen=True.")

        if set(group_names) != set(self._lr_schedulers.keys()):
            raise AssertionError("Mismatch between optimizer group names and LR schedulers.")

    @torch.no_grad()
    def project_log_scaling_controller(
        self,
        min_log: float = -12.0,
        max_log: float = 5.0,
        max_log_aspect: float = 0.0,
        max_aniso_ratio: float = DEFAULT_CANONICAL_MAX_ANISO_RATIO,
    ) -> int:
        """Project stored scaling parameters into finite bounds and anisotropy limits.

        In 'unordered_log' mode, clamps all 3 log-scales to [min_log, max_log] and optional
        max_log_aspect span. In 'canonical_ordered' mode, projects (l1, d12, d23) jointly so:
          - min_log <= l1 <= max_log
          - d12 >= 0, d23 >= 0
          - d12 + d23 <= min(ln(max_aniso_ratio), max_log_aspect [if >0], l1 - min_log)
        guaranteeing s1 >= s2 >= s3 >= exp(min_log) and s1 / s3 <= exp(delta_sum_cap).
        """
        values = self._scaling_controller.data
        if values.numel() == 0:
            return 0
        if self.scale_param_mode == "canonical_ordered":
            projected = project_canonical_scale_raw(
                values,
                min_log=min_log,
                max_log=max_log,
                max_log_aspect=max_log_aspect,
                max_aniso_ratio=max_aniso_ratio,
            )
        else:
            min_val = float(min_log)
            max_val = float(max_log)
            max_aspect = float(max_log_aspect)
            if not (math.isfinite(min_val) and math.isfinite(max_val)):
                raise ValueError(f"Expected finite bounds, got {min_log}, {max_log}.")
            if not (min_val < max_val):
                raise ValueError(f"Expected min_log < max_log, got {min_log}, {max_log}.")
            if not math.isfinite(max_aspect) or max_aspect < 0.0:
                raise ValueError(f"Expected finite max_log_aspect >= 0.0, got {max_log_aspect}.")
            projected = values.clamp(min_val, max_val)
            if max_aspect > 0.0:
                row_max = projected.max(dim=-1, keepdim=True).values
                row_min = projected.min(dim=-1, keepdim=True).values
                excess_mask = (row_max - row_min) > max_aspect
                if bool(excess_mask.any().item()):
                    half_span = 0.5 * max_aspect
                    mid = 0.5 * (row_max + row_min)
                    if (max_val - min_val) >= max_aspect:
                        mid = mid.clamp(min=min_val + half_span, max=max_val - half_span)
                    clamped_aniso = projected.clamp(min=mid - half_span, max=mid + half_span).clamp(min_val, max_val)
                    projected = torch.where(excess_mask, clamped_aniso, projected)
        changed = projected != values
        n_changed = int(changed.sum().item())
        if n_changed:
            values.copy_(projected)
        return n_changed

    def update_learning_rate(self, iteration: int) -> Dict[str, float]:
        """Update learning rate per step following Smol-GS v3 Appendix A.2 Eq. (9)."""
        if self.optimizer is None:
            raise RuntimeError("Optimizer is not initialized.")

        self.current_iteration = int(iteration)
        updated: Dict[str, float] = {}
        for param_group in self.optimizer.param_groups:
            name = param_group["name"]
            if name == "xyz" and self.xyz_frozen:
                lr = 0.0
            else:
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
            elif name in self.ENTROPY_GROUP_NAMES:
                if has_state:
                    active = True
                    status = "active"
                else:
                    active = False
                    status = "registered_idle_no_nll_yet"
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
                    "clock": str(cfg.get("clock", "global")),
                    "start_step": int(cfg.get("start_step", 0)),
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

    @property
    def next_gaussian_id(self) -> int:
        return int(self._next_gaussian_id)

    @property
    def geometry_cache_valid(self) -> bool:
        return bool(self._geometry_cache_valid)

    @property
    def geometry_cache_version(self) -> int:
        return int(self._geometry_cache_version)

    def _make_default_adc_buffer(
        self,
        buf_name: str,
        num_pts: int,
        created_iter: Optional[int] = None,
    ) -> torch.Tensor:
        spec_map = {name: (cols, dt) for name, cols, dt in self.ADC_BUFFER_SPECS}
        cols, buf_dtype = spec_map[buf_name]
        if buf_name == "last_visible_iter":
            return torch.full((num_pts, cols), -1, dtype=buf_dtype, device=self.device)
        if buf_name == "created_iter":
            init_iter = self.current_iteration if created_iter is None else int(created_iter)
            return torch.full((num_pts, cols), init_iter, dtype=buf_dtype, device=self.device)
        return torch.zeros((num_pts, cols), dtype=buf_dtype, device=self.device)

    @torch.no_grad()
    def init_adc_state(
        self,
        num_gaussians: Optional[int] = None,
        created_iter: Optional[int] = None,
    ) -> None:
        """Initialize per-Gaussian ADC statistics buffers and monotonic unique IDs."""
        n_pts = self.num_gaussians if num_gaussians is None else int(num_gaussians)
        if n_pts < 0:
            raise ValueError(f"num_gaussians must be non-negative, got {n_pts}.")
        resolved_created = 0 if created_iter is None else int(created_iter)
        for buf_name, _, _ in self.ADC_BUFFER_SPECS:
            setattr(
                self,
                buf_name,
                self._make_default_adc_buffer(buf_name, n_pts, created_iter=resolved_created),
            )
        self.gaussian_id = torch.arange(n_pts, dtype=torch.int64, device=self.device)
        self._next_gaussian_id = n_pts
        self._id_to_row_cache = None

    def get_gaussian_id_to_row_map(self) -> Dict[int, int]:
        """Return a mapping from persistent unique gaussian_id to current row index [0..N-1]."""
        if self._id_to_row_cache is None:
            ids_list = self.gaussian_id.detach().cpu().tolist()
            self._id_to_row_cache = {int(gid): row for row, gid in enumerate(ids_list)}
        return dict(self._id_to_row_cache)

    def get_row_indices_by_ids(self, gaussian_ids: torch.Tensor) -> torch.Tensor:
        """Resolve a 1D tensor or sequence of gaussian_id values to current row indices."""
        id_map = self.get_gaussian_id_to_row_map()
        if torch.is_tensor(gaussian_ids):
            query_list = gaussian_ids.detach().cpu().tolist()
        else:
            query_list = list(gaussian_ids)
        rows: List[int] = []
        for gid in query_list:
            key = int(gid)
            if key not in id_map:
                raise KeyError(f"Gaussian ID {key} is not present in active model.")
            rows.append(id_map[key])
        return torch.tensor(rows, dtype=torch.int64, device=self.device)

    @torch.no_grad()
    def invalidate_geometry_cache(self, refresh_aabb: Optional[bool] = None) -> None:
        """Invalidate Morton/ID caches and refresh AABB according to policy (never quantizes _xyz)."""
        self._cached_morton_codes = None
        self._cached_octree_code = None
        self._id_to_row_cache = None
        self._geometry_cache_valid = False
        self._geometry_cache_version += 1

        should_refresh = (
            (self.aabb_update_mode == "dynamic")
            if refresh_aabb is None
            else bool(refresh_aabb)
        )
        if should_refresh and self.num_gaussians > 0:
            self.update_aabb(freeze=False)

    @torch.no_grad()
    def update_gaussian_statistics(
        self,
        render_pkg: Dict[str, Any],
        iteration: Optional[int] = None,
        collect_grad: bool = True,
        collect_opacity: bool = True,
        grad_space: str = "viewspace",
    ) -> Dict[str, Any]:
        """Accumulate per-Gaussian gradient, predicted opacity, and visibility statistics.

        Must be called after loss.backward() and before optimizer.zero_grad().
        Never modifies Gaussian count, parameters, or autograd graphs.
        """
        if grad_space not in ("viewspace", "world"):
            raise ValueError(
                f"Unsupported grad_space {grad_space!r}; expected 'viewspace' or 'world'."
            )

        n_pts = self.num_gaussians
        resolved_iter = self.current_iteration if iteration is None else int(iteration)
        if n_pts == 0:
            return {
                "iteration": resolved_iter,
                "num_total": 0,
                "num_rendered": 0,
                "num_visible": 0,
                "grad_space": grad_space,
                "grad_updated": False,
                "opacity_updated": False,
            }

        if not isinstance(render_pkg, dict):
            raise TypeError(f"render_pkg must be a dict, got {type(render_pkg).__name__}.")
        if "rendered_to_abstract_idx" not in render_pkg or "visibility_filter" not in render_pkg:
            raise KeyError(
                "render_pkg must contain 'rendered_to_abstract_idx' and 'visibility_filter'."
            )

        rendered_idx = render_pkg["rendered_to_abstract_idx"]
        visibility_filter = render_pkg["visibility_filter"]
        if not torch.is_tensor(rendered_idx) or rendered_idx.ndim != 1:
            raise ValueError("render_pkg['rendered_to_abstract_idx'] must be a 1D tensor.")
        if rendered_idx.dtype not in (torch.int32, torch.int64):
            raise ValueError(
                f"rendered_to_abstract_idx must have integer dtype, got {rendered_idx.dtype}."
            )
        if not torch.is_tensor(visibility_filter) or visibility_filter.ndim != 1:
            raise ValueError("render_pkg['visibility_filter'] must be a 1D tensor.")
        if visibility_filter.dtype != torch.bool:
            raise ValueError(
                f"visibility_filter must have dtype torch.bool, got {visibility_filter.dtype}."
            )

        num_rendered = int(rendered_idx.shape[0])
        if int(visibility_filter.shape[0]) != num_rendered:
            raise ValueError(
                f"Shape mismatch: rendered_to_abstract_idx has {num_rendered}, "
                f"visibility_filter has {int(visibility_filter.shape[0])}."
            )

        rendered_idx_dev = rendered_idx.detach().to(device=self.device, dtype=torch.int64)
        vis_local = visibility_filter.detach().to(device=self.device, dtype=torch.bool)
        if num_rendered > 0:
            idx_min = int(rendered_idx_dev.min().item())
            idx_max = int(rendered_idx_dev.max().item())
            if idx_min < 0 or idx_max >= n_pts:
                raise ValueError(
                    f"rendered_to_abstract_idx out of bounds [0, {n_pts - 1}]: min={idx_min}, max={idx_max}."
                )
            if int(torch.unique(rendered_idx_dev).numel()) != num_rendered:
                raise ValueError("Duplicate indices detected in rendered_to_abstract_idx.")

        vis_abstract_idx = rendered_idx_dev[vis_local]
        num_visible = int(vis_abstract_idx.shape[0])

        if "visible_abstract_idx" in render_pkg and render_pkg["visible_abstract_idx"] is not None:
            provided_vis_idx = render_pkg["visible_abstract_idx"].detach().to(
                device=self.device, dtype=torch.int64
            )
            if tuple(provided_vis_idx.shape) != (num_visible,) or not bool(
                torch.equal(provided_vis_idx, vis_abstract_idx)
            ):
                raise ValueError(
                    "render_pkg['visible_abstract_idx'] is inconsistent with "
                    "rendered_to_abstract_idx[visibility_filter]."
                )

        # Visibility lifecycle updates for ALL N Gaussians on every observed iteration
        self.observation_steps.add_(1)
        self.consecutive_invisible_steps.add_(1)
        if num_visible > 0:
            ones_i64 = torch.ones((num_visible, 1), dtype=torch.int64, device=self.device)
            self.visibility_count.index_add_(0, vis_abstract_idx, ones_i64)
            self.consecutive_invisible_steps[vis_abstract_idx] = 0
            self.last_visible_iter[vis_abstract_idx] = resolved_iter
        else:
            ones_i64 = None

        grad_updated = False
        if collect_grad and num_visible > 0:
            if grad_space == "viewspace":
                viewspace_points = render_pkg.get("viewspace_points")
                if viewspace_points is None or not torch.is_tensor(viewspace_points):
                    raise ValueError(
                        "render_pkg['viewspace_points'] is required for grad_space='viewspace'."
                    )
                if viewspace_points.grad is None:
                    raise RuntimeError(
                        "viewspace_points.grad is None; pass retain_grad=True to render_smol() "
                        "and call update_gaussian_statistics() after backward() and before zero_grad()."
                    )
                vs_grad = viewspace_points.grad
                if vs_grad.ndim != 2 or vs_grad.shape[0] != num_rendered or vs_grad.shape[1] < 2:
                    raise ValueError(
                        f"viewspace_points.grad must have shape ({num_rendered}, >=2), "
                        f"got {tuple(vs_grad.shape)}."
                    )
                grad_vec = vs_grad[vis_local, :2].detach().to(device=self.device, dtype=torch.float32)
            else:
                if self._xyz.grad is None:
                    raise RuntimeError(
                        "_xyz.grad is None; call update_gaussian_statistics() after backward() "
                        "and before zero_grad()."
                    )
                grad_vec = (
                    self._xyz.grad[vis_abstract_idx]
                    .detach()
                    .to(device=self.device, dtype=torch.float32)
                )

            if not bool(torch.isfinite(grad_vec).all().item()):
                raise ValueError(f"{grad_space} gradient contains NaN or Inf values.")
            grad_norm = torch.linalg.norm(grad_vec, dim=-1, keepdim=True)
            self.grad_accum.index_add_(0, vis_abstract_idx, grad_norm)
            self.grad_count.index_add_(0, vis_abstract_idx, ones_i64)
            grad_updated = True

        opacity_updated = False
        if collect_opacity and num_visible > 0:
            opacity_tensor = render_pkg.get("opacity")
            if opacity_tensor is None or not torch.is_tensor(opacity_tensor):
                raise ValueError("render_pkg['opacity'] is required for opacity statistics.")
            if tuple(opacity_tensor.shape) != (num_rendered, 1):
                raise ValueError(
                    f"render_pkg['opacity'] must have shape ({num_rendered}, 1), "
                    f"got {tuple(opacity_tensor.shape)}."
                )
            vis_opacity = (
                opacity_tensor[vis_local]
                .detach()
                .to(device=self.device, dtype=torch.float32)
            )
            if not bool(torch.isfinite(vis_opacity).all().item()):
                raise ValueError("render_pkg['opacity'] contains NaN or Inf values.")
            if bool(((vis_opacity < -1e-6) | (vis_opacity > 1.0 + 1e-6)).any().item()):
                raise ValueError(
                    "render_pkg['opacity'] must lie in [0, 1] (Abs(Tanh) output from SmolAttributeDecoder)."
                )
            self.opacity_accum.index_add_(0, vis_abstract_idx, vis_opacity)
            self.opacity_count.index_add_(0, vis_abstract_idx, ones_i64)
            opacity_updated = True

        return {
            "iteration": resolved_iter,
            "num_total": n_pts,
            "num_rendered": num_rendered,
            "num_visible": num_visible,
            "grad_space": grad_space,
            "grad_updated": grad_updated,
            "opacity_updated": opacity_updated,
        }

    @torch.no_grad()
    def reset_adc_window_statistics(
        self,
        reset_grad: bool = True,
        reset_opacity: bool = True,
        reset_visibility_window: bool = True,
    ) -> None:
        """Reset windowed ADC accumulators without altering persistent visibility/lifecycle buffers."""
        if reset_grad:
            self.grad_accum.zero_()
            self.grad_count.zero_()
        if reset_opacity:
            self.opacity_accum.zero_()
            self.opacity_count.zero_()
        if reset_visibility_window:
            self.visibility_count.zero_()

    @torch.no_grad()
    def compute_gradient_scores(self, min_grad_observations: int = 1) -> Dict[str, torch.Tensor]:
        """Compute per-Gaussian mean coordinate gradient scores; invalid entries remain NaN."""
        if min_grad_observations < 1:
            raise ValueError(
                f"min_grad_observations must be >= 1, got {min_grad_observations}."
            )
        n_pts = self.num_gaussians
        counts = self.grad_count[:, 0]
        valid_mask = counts >= int(min_grad_observations)
        unobserved_mask = counts == 0
        scores = torch.full((n_pts,), float("nan"), dtype=torch.float32, device=self.device)
        if bool(valid_mask.any().item()):
            scores[valid_mask] = (
                self.grad_accum[valid_mask, 0] / counts[valid_mask].to(torch.float32)
            )
        return {
            "gradient_score": scores,
            "valid_mask": valid_mask,
            "unobserved_mask": unobserved_mask,
            "grad_count": counts.clone(),
        }

    @torch.no_grad()
    def compute_average_opacity(self, min_opacity_observations: int = 1) -> Dict[str, torch.Tensor]:
        """Compute per-Gaussian mean predicted opacity; unobserved/invalid entries remain NaN (never 0)."""
        if min_opacity_observations < 1:
            raise ValueError(
                f"min_opacity_observations must be >= 1, got {min_opacity_observations}."
            )
        n_pts = self.num_gaussians
        counts = self.opacity_count[:, 0]
        valid_mask = counts >= int(min_opacity_observations)
        unobserved_mask = counts == 0
        avg_opacity = torch.full((n_pts,), float("nan"), dtype=torch.float32, device=self.device)
        if bool(valid_mask.any().item()):
            avg_opacity[valid_mask] = (
                self.opacity_accum[valid_mask, 0] / counts[valid_mask].to(torch.float32)
            )
        return {
            "average_opacity": avg_opacity,
            "valid_mask": valid_mask,
            "unobserved_mask": unobserved_mask,
            "opacity_count": counts.clone(),
        }

    @torch.no_grad()
    def get_visibility_statistics(self) -> Dict[str, torch.Tensor]:
        """Return read-only clones of visibility and lifecycle statistics."""
        return {
            "observation_steps": self.observation_steps[:, 0].detach().clone(),
            "visibility_count": self.visibility_count[:, 0].detach().clone(),
            "consecutive_invisible_steps": self.consecutive_invisible_steps[:, 0].detach().clone(),
            "last_visible_iter": self.last_visible_iter[:, 0].detach().clone(),
            "created_iter": self.created_iter[:, 0].detach().clone(),
            "never_visible_mask": (self.last_visible_iter[:, 0] < 0).detach().clone(),
        }

    @torch.no_grad()
    def summarize_adc_statistics(
        self,
        grad_threshold: float = 2e-4,
        opacity_threshold: float = 0.005,
        min_grad_observations: int = 1,
        min_opacity_observations: int = 5,
        invisible_steps_threshold: int = 500,
    ) -> Dict[str, Any]:
        """Compute read-only distribution quantiles and candidate densify/prune proportions."""
        n_pts = self.num_gaussians
        grad_info = self.compute_gradient_scores(min_grad_observations=min_grad_observations)
        opa_info = self.compute_average_opacity(min_opacity_observations=min_opacity_observations)
        vis_info = self.get_visibility_statistics()

        def _quantile_summary(values: torch.Tensor) -> Dict[str, Any]:
            if values.numel() == 0:
                return {
                    "count": 0,
                    "min": None,
                    "mean": None,
                    "p10": None,
                    "p50": None,
                    "p90": None,
                    "p95": None,
                    "p99": None,
                    "max": None,
                }
            vf = values.to(torch.float32)
            qs = torch.quantile(
                vf,
                torch.tensor([0.10, 0.50, 0.90, 0.95, 0.99], dtype=torch.float32, device=vf.device),
            )
            return {
                "count": int(vf.numel()),
                "min": float(vf.min().item()),
                "mean": float(vf.mean().item()),
                "p10": float(qs[0].item()),
                "p50": float(qs[1].item()),
                "p90": float(qs[2].item()),
                "p95": float(qs[3].item()),
                "p99": float(qs[4].item()),
                "max": float(vf.max().item()),
            }

        grad_valid = grad_info["valid_mask"]
        grad_vals = grad_info["gradient_score"][grad_valid]
        cand_densify_mask = grad_valid & (grad_info["gradient_score"] > float(grad_threshold))

        opa_valid = opa_info["valid_mask"]
        opa_vals = opa_info["average_opacity"][opa_valid]
        cand_low_opa_mask = opa_valid & (opa_info["average_opacity"] < float(opacity_threshold))

        cand_invis_mask = (
            (vis_info["observation_steps"] >= int(invisible_steps_threshold))
            & (vis_info["consecutive_invisible_steps"] >= int(invisible_steps_threshold))
        )
        cand_prune_union_mask = cand_low_opa_mask | cand_invis_mask

        vis_counts_f = vis_info["visibility_count"].to(torch.float32)
        return {
            "num_gaussians": n_pts,
            "thresholds": {
                "grad_threshold": float(grad_threshold),
                "opacity_threshold": float(opacity_threshold),
                "min_grad_observations": int(min_grad_observations),
                "min_opacity_observations": int(min_opacity_observations),
                "invisible_steps_threshold": int(invisible_steps_threshold),
            },
            "gradient": {
                **_quantile_summary(grad_vals),
                "unobserved_count": int(grad_info["unobserved_mask"].sum().item()),
                "cand_densify_count": int(cand_densify_mask.sum().item()),
                "cand_densify_ratio": float(cand_densify_mask.sum().item() / n_pts) if n_pts > 0 else 0.0,
            },
            "opacity": {
                **_quantile_summary(opa_vals),
                "unobserved_count": int(opa_info["unobserved_mask"].sum().item()),
                "cand_low_opacity_count": int(cand_low_opa_mask.sum().item()),
                "cand_low_opacity_ratio": float(cand_low_opa_mask.sum().item() / n_pts) if n_pts > 0 else 0.0,
            },
            "visibility": {
                **_quantile_summary(vis_counts_f),
                "never_visible_count": int(vis_info["never_visible_mask"].sum().item()),
                "zero_window_vis_count": int((vis_info["visibility_count"] == 0).sum().item()),
                "consecutive_invisible_p50": float(
                    torch.quantile(vis_info["consecutive_invisible_steps"].to(torch.float32), 0.50).item()
                ) if n_pts > 0 else None,
                "consecutive_invisible_p90": float(
                    torch.quantile(vis_info["consecutive_invisible_steps"].to(torch.float32), 0.90).item()
                ) if n_pts > 0 else None,
                "consecutive_invisible_max": int(vis_info["consecutive_invisible_steps"].max().item()) if n_pts > 0 else None,
                "cand_invisible_count": int(cand_invis_mask.sum().item()),
                "cand_invisible_ratio": float(cand_invis_mask.sum().item() / n_pts) if n_pts > 0 else 0.0,
            },
            "cand_prune_union_count": int(cand_prune_union_mask.sum().item()),
            "cand_prune_union_ratio": float(cand_prune_union_mask.sum().item() / n_pts) if n_pts > 0 else 0.0,
        }

    @staticmethod
    def _migrate_adam_state_entry(
        stored_state: Optional[Dict[str, Any]],
        mode: str,
        param_shape_before: Tuple[int, ...],
        ext_tensor: Optional[torch.Tensor] = None,
        keep_mask: Optional[torch.Tensor] = None,
        gather_indices: Optional[torch.Tensor] = None,
    ) -> Optional[Dict[str, Any]]:
        """Safely migrate an Adam state dict across cat/prune/replace without mutating stored_state."""
        if stored_state is None:
            return None

        moment_keys = {"exp_avg", "exp_avg_sq", "max_exp_avg_sq"}
        new_state: Dict[str, Any] = {}
        for state_key, state_val in stored_state.items():
            if not torch.is_tensor(state_val):
                new_state[state_key] = state_val
                continue

            # PyTorch Adam 'step' is a 0-D scalar tensor shared by the whole Parameter;
            # never slice or concatenate it along dim=0.
            if state_key == "step" or state_val.ndim == 0:
                new_state[state_key] = state_val.detach().clone()
                continue

            if state_key in moment_keys or tuple(state_val.shape) == param_shape_before:
                if tuple(state_val.shape) != param_shape_before:
                    raise ValueError(
                        f"Adam state '{state_key}' shape {tuple(state_val.shape)} does not match "
                        f"parameter shape {param_shape_before}."
                    )
                if mode == "replace":
                    assert ext_tensor is not None
                    new_state[state_key] = torch.zeros(
                        tuple(ext_tensor.shape),
                        dtype=state_val.dtype,
                        device=state_val.device,
                    )
                elif mode == "cat":
                    assert ext_tensor is not None
                    zeros_ext = torch.zeros(
                        (ext_tensor.shape[0], *state_val.shape[1:]),
                        dtype=state_val.dtype,
                        device=state_val.device,
                    )
                    new_state[state_key] = torch.cat((state_val.detach(), zeros_ext), dim=0)
                elif mode == "prune":
                    assert keep_mask is not None
                    mask_on_state_dev = keep_mask.to(device=state_val.device, dtype=torch.bool)
                    new_state[state_key] = state_val.detach()[mask_on_state_dev].clone()
                elif mode == "gather":
                    assert gather_indices is not None
                    idx_on_state_dev = gather_indices.to(device=state_val.device, dtype=torch.long)
                    new_state[state_key] = state_val.detach()[idx_on_state_dev].clone()
                else:
                    raise ValueError(f"Unknown optimizer state migration mode: {mode!r}.")
            else:
                raise ValueError(
                    f"Unsupported non-scalar Adam state '{state_key}' with shape "
                    f"{tuple(state_val.shape)} (expected scalar or {param_shape_before})."
                )
        return new_state

    def validate_dynamic_state(self, check_optimizer: bool = True) -> Dict[str, Any]:
        """Validate per-Gaussian parameter shapes, optimizer states, IDs, and ADC buffers."""
        self._validate_parameter_consistency()
        n_pts = self.num_gaussians

        if n_pts > 0:
            for attr_name in self.active_param_attr_map.values():
                tensor = getattr(self, attr_name)
                if not isinstance(tensor, nn.Parameter):
                    raise AssertionError(f"{attr_name} must be an nn.Parameter when N={n_pts} > 0.")
                if tensor.device != self.device:
                    raise AssertionError(f"{attr_name} device {tensor.device} != model device {self.device}.")

        for buf_name, cols, expected_dtype in self.ADC_BUFFER_SPECS:
            if not hasattr(self, buf_name):
                raise AssertionError(f"Missing ADC buffer '{buf_name}'.")
            buf = getattr(self, buf_name)
            if not torch.is_tensor(buf):
                raise AssertionError(f"ADC buffer '{buf_name}' must be a torch.Tensor.")
            if tuple(buf.shape) != (n_pts, cols):
                raise AssertionError(
                    f"ADC buffer '{buf_name}' shape {tuple(buf.shape)} != ({n_pts}, {cols})."
                )
            if buf.dtype != expected_dtype:
                raise AssertionError(
                    f"ADC buffer '{buf_name}' dtype {buf.dtype} != {expected_dtype}."
                )
            if buf.device != self.device:
                raise AssertionError(f"ADC buffer '{buf_name}' device {buf.device} != {self.device}.")
            if buf.requires_grad:
                raise AssertionError(f"ADC buffer '{buf_name}' must have requires_grad=False.")
            if buf.is_floating_point():
                if not bool(torch.isfinite(buf).all().item()):
                    raise AssertionError(f"ADC buffer '{buf_name}' contains NaN or Inf.")
            if buf_name in self.ADC_COUNT_BUFFERS and n_pts > 0:
                if bool((buf < 0).any().item()):
                    raise AssertionError(f"Count buffer '{buf_name}' contains negative values.")
            if buf_name == "last_visible_iter" and n_pts > 0:
                if bool((buf < -1).any().item()):
                    raise AssertionError("ADC buffer 'last_visible_iter' contains values < -1.")

        if not hasattr(self, "gaussian_id") or not torch.is_tensor(self.gaussian_id):
            raise AssertionError("Missing tensor 'gaussian_id'.")
        if tuple(self.gaussian_id.shape) != (n_pts,):
            raise AssertionError(
                f"gaussian_id shape {tuple(self.gaussian_id.shape)} != ({n_pts},)."
            )
        if self.gaussian_id.dtype != torch.int64:
            raise AssertionError(f"gaussian_id dtype {self.gaussian_id.dtype} != torch.int64.")
        if self.gaussian_id.device != self.device:
            raise AssertionError(f"gaussian_id device {self.gaussian_id.device} != {self.device}.")
        if self.gaussian_id.requires_grad:
            raise AssertionError("gaussian_id must have requires_grad=False.")
        if n_pts > 0:
            if bool((self.gaussian_id < 0).any().item()):
                raise AssertionError("gaussian_id contains negative IDs.")
            if bool((self.gaussian_id >= self._next_gaussian_id).any().item()):
                raise AssertionError(
                    f"gaussian_id exceeds _next_gaussian_id={self._next_gaussian_id}."
                )
            if int(torch.unique(self.gaussian_id).numel()) != n_pts:
                raise AssertionError("Duplicate values detected in gaussian_id.")

        for mlp_name in self.active_mlp_names:
            for p_name, p in getattr(self, mlp_name).named_parameters():
                if not bool(torch.isfinite(p).all().item()):
                    raise AssertionError(f"Shared MLP parameter {mlp_name}.{p_name} has NaN or Inf.")

        num_opt_entries = 0
        if check_optimizer and self.optimizer is not None:
            self.verify_optimizer_registration()
            active_params = []
            for group in self.optimizer.param_groups:
                gname = group["name"]
                if gname in self.active_param_attr_map:
                    model_param = getattr(self, self.active_param_attr_map[gname])
                    if group["params"][0] is not model_param:
                        raise AssertionError(
                            f"Optimizer param_group '{gname}' reference diverges from model.{self.active_param_attr_map[gname]}."
                        )
                active_params.extend(group["params"])

            active_param_set = set(active_params)
            state_keys = set(self.optimizer.state.keys())
            stale_keys = state_keys - active_param_set
            if stale_keys:
                raise AssertionError(
                    f"Found {len(stale_keys)} stale Parameter object(s) left in optimizer.state."
                )

            for p in active_params:
                if p not in self.optimizer.state:
                    continue
                num_opt_entries += 1
                st = self.optimizer.state[p]
                for sk, sv in st.items():
                    if not torch.is_tensor(sv):
                        continue
                    if sk in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                        if tuple(sv.shape) != tuple(p.shape):
                            raise AssertionError(
                                f"Optimizer state '{sk}' shape {tuple(sv.shape)} != param shape {tuple(p.shape)}."
                            )
                    elif sk == "step":
                        if sv.ndim != 0:
                            raise AssertionError(
                                f"Adam 'step' must be a 0-D scalar tensor, got shape {tuple(sv.shape)}."
                            )
                    if sv.is_floating_point() and not bool(torch.isfinite(sv).all().item()):
                        raise AssertionError(f"Optimizer state '{sk}' contains NaN or Inf.")

        if self.optimizer is not None and self.xyz_frozen:
            xyz_group = next((g for g in self.optimizer.param_groups if g.get("name") == "xyz"), None)
            if xyz_group is None:
                raise AssertionError("Expected 'xyz' group in optimizer even when xyz_frozen=True.")
            if float(xyz_group["lr"]) != 0.0:
                raise AssertionError(f"Frozen 'xyz' group lr must be 0.0, got {xyz_group['lr']}.")

        return {
            "num_gaussians": n_pts,
            "num_optimizer_state_entries": num_opt_entries,
            "geometry_cache_version": self.geometry_cache_version,
            "geometry_cache_valid": self.geometry_cache_valid,
            "next_gaussian_id": self.next_gaussian_id,
        }

    def _validate_append_inputs(
        self,
        new_xyz: torch.Tensor,
        new_feature: torch.Tensor,
        new_scaling_controller: torch.Tensor,
        metadata: Optional[Dict[str, torch.Tensor]],
        new_rotation: Optional[torch.Tensor] = None,
    ) -> int:
        expected_specs: List[Tuple[str, torch.Tensor, int]] = [
            ("new_xyz", new_xyz, 3),
            ("new_feature", new_feature, self.feat_dim),
            ("new_scaling_controller", new_scaling_controller, 3),
        ]
        if self.use_explicit_rotation:
            rot_cols = self.explicit_rotation_dim
            if new_rotation is None:
                raise ValueError(
                    f"new_rotation [K, {rot_cols}] must be provided to append_gaussians when use_explicit_rotation=True."
                )
            expected_specs.append(("new_rotation", new_rotation, rot_cols))
        counts: List[int] = []
        for name, tensor, cols in expected_specs:
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}.")
            if tensor.ndim != 2 or tensor.shape[1] != cols:
                raise ValueError(f"{name} must have shape [K, {cols}], got {tuple(tensor.shape)}.")
            if tensor.dtype != torch.float32:
                raise ValueError(f"{name} must have dtype float32, got {tensor.dtype}.")
            if tensor.device != self.device:
                raise ValueError(f"{name} device {tensor.device} does not match model device {self.device}.")
            if tensor.shape[0] > 0 and not bool(torch.isfinite(tensor).all().item()):
                raise ValueError(f"{name} contains NaN or Inf values.")
            counts.append(int(tensor.shape[0]))

        if len(set(counts)) != 1:
            raise ValueError(
                f"Mismatched batch sizes in append_gaussians: counts={counts}."
            )
        num_add = counts[0]

        if metadata is not None:
            if not isinstance(metadata, dict):
                raise TypeError(f"metadata must be a dict or None, got {type(metadata).__name__}.")
            spec_map = {name: (cols, dt) for name, cols, dt in self.ADC_BUFFER_SPECS}
            for k, val in metadata.items():
                if k not in spec_map:
                    raise KeyError(f"Unknown ADC metadata key {k!r}; expected subset of {tuple(spec_map.keys())}.")
                cols, expected_dtype = spec_map[k]
                if not isinstance(val, torch.Tensor):
                    raise TypeError(f"metadata[{k!r}] must be a torch.Tensor.")
                if tuple(val.shape) != (num_add, cols):
                    raise ValueError(
                        f"metadata[{k!r}] must have shape ({num_add}, {cols}), got {tuple(val.shape)}."
                    )
                if val.dtype != expected_dtype:
                    raise ValueError(
                        f"metadata[{k!r}] dtype {val.dtype} does not match expected {expected_dtype}."
                    )
                if val.device != self.device:
                    raise ValueError(
                        f"metadata[{k!r}] device {val.device} does not match model device {self.device}."
                    )
                if num_add > 0 and val.is_floating_point() and not bool(torch.isfinite(val).all().item()):
                    raise ValueError(f"metadata[{k!r}] contains NaN or Inf values.")
                if k in self.ADC_COUNT_BUFFERS and num_add > 0 and bool((val < 0).any().item()):
                    raise ValueError(f"metadata[{k!r}] count buffer cannot be negative.")
                if k == "last_visible_iter" and num_add > 0 and bool((val < -1).any().item()):
                    raise ValueError(f"metadata[{k!r}] cannot contain values < -1.")
        return num_add

    @torch.no_grad()
    def append_gaussians(
        self,
        new_xyz: torch.Tensor,
        new_feature: torch.Tensor,
        new_scaling_controller: torch.Tensor,
        metadata: Optional[Dict[str, torch.Tensor]] = None,
        refresh_aabb: Optional[bool] = None,
        new_rotation: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Atomically append K Abstract Gaussians, migrate Adam states, extend ADC buffers, and assign IDs."""
        num_add = self._validate_append_inputs(
            new_xyz,
            new_feature,
            new_scaling_controller,
            metadata,
            new_rotation=new_rotation,
        )
        param_attr_map = self.active_param_attr_map
        if num_add == 0:
            return {
                "num_gaussians": self.num_gaussians,
                "num_added": 0,
                "new_gaussian_ids": torch.empty((0,), dtype=torch.int64, device=self.device),
                "params": {k: getattr(self, v) for k, v in param_attr_map.items()},
                "is_noop": True,
            }

        self.validate_dynamic_state(check_optimizer=(self.optimizer is not None))

        ext_map = {
            "xyz": new_xyz.detach(),
            "feature": new_feature.detach(),
            "scaling_controller": new_scaling_controller.detach(),
        }
        if self.use_explicit_rotation:
            assert new_rotation is not None
            ext_map["explicit_rotation"] = new_rotation.detach()

        staged_params: Dict[str, nn.Parameter] = {}
        for name, attr_name in param_attr_map.items():
            old_tensor = getattr(self, attr_name).detach()
            cat_data = torch.cat((old_tensor, ext_map[name]), dim=0).clone()
            staged_params[name] = nn.Parameter(cat_data.requires_grad_(True))

        staged_opt_updates: List[Tuple[Dict[str, Any], nn.Parameter, nn.Parameter, Optional[Dict[str, Any]]]] = []
        if self.optimizer is not None:
            for group in self.optimizer.param_groups:
                gname = group["name"]
                if gname not in param_attr_map:
                    continue
                old_param = group["params"][0]
                stored_state = self.optimizer.state.get(old_param, None)
                new_state = self._migrate_adam_state_entry(
                    stored_state=stored_state,
                    mode="cat",
                    param_shape_before=tuple(old_param.shape),
                    ext_tensor=ext_map[gname],
                )
                staged_opt_updates.append((group, old_param, staged_params[gname], new_state))

        staged_buffers: Dict[str, torch.Tensor] = {}
        for buf_name, _, _ in self.ADC_BUFFER_SPECS:
            old_buf = getattr(self, buf_name)
            if metadata is not None and buf_name in metadata:
                ext_buf = metadata[buf_name].detach().clone()
            else:
                ext_buf = self._make_default_adc_buffer(
                    buf_name, num_add, created_iter=self.current_iteration
                )
            staged_buffers[buf_name] = torch.cat((old_buf.detach(), ext_buf), dim=0)

        new_ids = torch.arange(
            self._next_gaussian_id,
            self._next_gaussian_id + num_add,
            dtype=torch.int64,
            device=self.device,
        )
        staged_gaussian_id = torch.cat((self.gaussian_id.detach(), new_ids), dim=0)
        new_next_id = self._next_gaussian_id + num_add

        # Atomic commit phase
        for group, old_param, new_param, new_state in staged_opt_updates:
            if old_param in self.optimizer.state:
                del self.optimizer.state[old_param]
            if new_state is not None:
                self.optimizer.state[new_param] = new_state
            group["params"][0] = new_param

        for name, attr_name in param_attr_map.items():
            setattr(self, attr_name, staged_params[name])
        for buf_name, buf_val in staged_buffers.items():
            setattr(self, buf_name, buf_val)
        self.gaussian_id = staged_gaussian_id
        self._next_gaussian_id = new_next_id

        self.invalidate_geometry_cache(refresh_aabb=refresh_aabb)
        self.validate_dynamic_state(check_optimizer=(self.optimizer is not None))

        return {
            "num_gaussians": self.num_gaussians,
            "num_added": num_add,
            "new_gaussian_ids": new_ids.clone(),
            "params": {k: getattr(self, v) for k, v in param_attr_map.items()},
            "is_noop": False,
        }

    def _select_fallback_keep_indices(self, currently_kept: torch.Tensor, num_needed: int) -> torch.Tensor:
        """Engineering safety guard (not Smol-GS algorithm): pick candidates to keep if all would be pruned."""
        pruned_idx = torch.nonzero(~currently_kept, as_tuple=False).squeeze(1)
        if pruned_idx.numel() == 0 or num_needed <= 0:
            return torch.empty((0,), dtype=torch.int64, device=self.device)

        opa_cnt = self.opacity_count[pruned_idx, 0]
        opa_acc = self.opacity_accum[pruned_idx, 0]
        mean_opa = torch.where(
            opa_cnt > 0,
            opa_acc / torch.clamp_min(opa_cnt, 1).to(torch.float32),
            torch.full((pruned_idx.shape[0],), -1.0, dtype=torch.float32, device=self.device),
        )
        invis = self.consecutive_invisible_steps[pruned_idx, 0]
        candidates = [
            (
                float(mean_opa[pos].item()),
                -int(invis[pos].item()),
                -int(pruned_idx[pos].item()),
                int(pruned_idx[pos].item()),
            )
            for pos in range(pruned_idx.shape[0])
        ]
        candidates.sort(reverse=True)
        chosen = [entry[3] for entry in candidates[:num_needed]]
        return torch.tensor(chosen, dtype=torch.int64, device=self.device)

    @torch.no_grad()
    def prune_gaussians(
        self,
        keep_mask: Optional[torch.Tensor] = None,
        prune_mask: Optional[torch.Tensor] = None,
        min_num_gaussians: int = 1,
        allow_empty_fallback: bool = False,
        refresh_aabb: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Atomically prune Abstract Gaussians, migrate Adam states, slice ADC buffers, and update IDs."""
        if (keep_mask is None) == (prune_mask is None):
            raise ValueError(
                "Provide exactly one of keep_mask or prune_mask (mutually exclusive to avoid inversion bugs)."
            )
        if not isinstance(min_num_gaussians, int) or isinstance(min_num_gaussians, bool) or min_num_gaussians < 1:
            raise ValueError(f"min_num_gaussians must be an int >= 1, got {min_num_gaussians!r}.")

        num_total = self.num_gaussians
        if num_total == 0:
            raise ValueError("Cannot prune Gaussians from an empty model (N=0).")

        raw_mask = keep_mask if keep_mask is not None else prune_mask
        mask_name = "keep_mask" if keep_mask is not None else "prune_mask"
        if not isinstance(raw_mask, torch.Tensor):
            raise TypeError(f"{mask_name} must be a torch.Tensor, got {type(raw_mask).__name__}.")
        if raw_mask.dtype != torch.bool:
            raise ValueError(f"{mask_name} must have dtype torch.bool, got {raw_mask.dtype}.")
        if raw_mask.ndim != 1 or raw_mask.shape[0] != num_total:
            raise ValueError(
                f"{mask_name} must have shape ({num_total},), got {tuple(raw_mask.shape)}."
            )
        if raw_mask.device != self.device:
            raise ValueError(
                f"{mask_name} device {raw_mask.device} does not match model device {self.device}."
            )

        resolved_keep = raw_mask.detach().clone() if keep_mask is not None else (~raw_mask.detach())
        num_keep = int(resolved_keep.sum().item())
        effective_min = min(min_num_gaussians, num_total)
        fallback_triggered = False

        if num_keep < effective_min:
            if not allow_empty_fallback:
                raise ValueError(
                    f"Pruning would leave {num_keep} Gaussians (< min_num_gaussians={effective_min}); "
                    "empty or under-minimum models are rejected."
                )
            num_needed = effective_min - num_keep
            rescue_idx = self._select_fallback_keep_indices(resolved_keep, num_needed)
            resolved_keep[rescue_idx] = True
            fallback_triggered = True
            warnings.warn(
                f"Engineering safety guard triggered in prune_gaussians: rescued {int(rescue_idx.numel())} "
                f"Gaussian(s) to maintain min_num_gaussians={effective_min} (not part of Smol-GS algorithm).",
                RuntimeWarning,
                stacklevel=2,
            )
            num_keep = int(resolved_keep.sum().item())

        param_attr_map = self.active_param_attr_map
        if num_keep == num_total:
            return {
                "num_gaussians": num_total,
                "num_pruned": 0,
                "kept_gaussian_ids": self.gaussian_id.detach().clone(),
                "removed_gaussian_ids": torch.empty((0,), dtype=torch.int64, device=self.device),
                "params": {k: getattr(self, v) for k, v in param_attr_map.items()},
                "fallback_triggered": fallback_triggered,
                "is_noop": True,
            }

        self.validate_dynamic_state(check_optimizer=(self.optimizer is not None))

        staged_params: Dict[str, nn.Parameter] = {}
        for name, attr_name in param_attr_map.items():
            old_tensor = getattr(self, attr_name).detach()
            pruned_data = old_tensor[resolved_keep].clone()
            staged_params[name] = nn.Parameter(pruned_data.requires_grad_(True))

        staged_opt_updates: List[Tuple[Dict[str, Any], nn.Parameter, nn.Parameter, Optional[Dict[str, Any]]]] = []
        if self.optimizer is not None:
            for group in self.optimizer.param_groups:
                gname = group["name"]
                if gname not in param_attr_map:
                    continue
                old_param = group["params"][0]
                stored_state = self.optimizer.state.get(old_param, None)
                new_state = self._migrate_adam_state_entry(
                    stored_state=stored_state,
                    mode="prune",
                    param_shape_before=tuple(old_param.shape),
                    keep_mask=resolved_keep,
                )
                staged_opt_updates.append((group, old_param, staged_params[gname], new_state))

        staged_buffers: Dict[str, torch.Tensor] = {}
        for buf_name, _, _ in self.ADC_BUFFER_SPECS:
            old_buf = getattr(self, buf_name).detach()
            staged_buffers[buf_name] = old_buf[resolved_keep].clone()

        kept_ids = self.gaussian_id.detach()[resolved_keep].clone()
        removed_ids = self.gaussian_id.detach()[~resolved_keep].clone()

        # Atomic commit phase
        for group, old_param, new_param, new_state in staged_opt_updates:
            if old_param in self.optimizer.state:
                del self.optimizer.state[old_param]
            if new_state is not None:
                self.optimizer.state[new_param] = new_state
            group["params"][0] = new_param

        for name, attr_name in param_attr_map.items():
            setattr(self, attr_name, staged_params[name])
        for buf_name, buf_val in staged_buffers.items():
            setattr(self, buf_name, buf_val)
        self.gaussian_id = kept_ids

        self.invalidate_geometry_cache(refresh_aabb=refresh_aabb)
        self.validate_dynamic_state(check_optimizer=(self.optimizer is not None))

        return {
            "num_gaussians": self.num_gaussians,
            "num_pruned": num_total - self.num_gaussians,
            "kept_gaussian_ids": kept_ids.clone(),
            "removed_gaussian_ids": removed_ids,
            "params": {k: getattr(self, v) for k, v in param_attr_map.items()},
            "fallback_triggered": fallback_triggered,
            "is_noop": False,
        }

    @torch.no_grad()
    def commit_coordinate_quantization(
        self,
        depth: Optional[int] = None,
        policy: str = "first",
        aabb: Optional[SmolAABB] = None,
        freeze_xyz: bool = True,
        out_of_bounds: str = "raise",
    ) -> Dict[str, Any]:
        """Atomically quantize coordinates, deduplicate voxel collisions, reorder by Morton, and commit Stage 5 geometry."""
        if self.geometry_committed:
            raise RuntimeError("Coordinate quantization has already been committed on this model.")
        num_total = self.num_gaussians
        if num_total == 0:
            raise ValueError("Cannot commit coordinate quantization on empty model (N=0).")

        self.validate_dynamic_state(check_optimizer=(self.optimizer is not None))
        resolved_depth = int(self.octree_depth if depth is None else depth)
        if resolved_depth != self.octree_depth:
            raise ValueError(
                f"commit_coordinate_quantization depth {resolved_depth} != model.octree_depth {self.octree_depth}."
            )

        xyz_src = self._xyz.detach()
        if aabb is None:
            frozen_aabb = compute_aabb(xyz_src, depth=resolved_depth, is_frozen=True)
        else:
            validate_geometry_metadata(
                aabb,
                depth=resolved_depth,
                expected_mlp_oct_in_dim=self.octree_code_dim,
            )
            frozen_aabb = aabb.to(device=self.device, dtype=torch.float32).freeze()

        dedup = deduplicate_voxels(
            xyz=xyz_src,
            aabb=frozen_aabb,
            depth=resolved_depth,
            policy=policy,
            out_of_bounds=out_of_bounds,
            validate_inputs=True,
        )
        idx = dedup.sorted_keep_indices.to(device=self.device, dtype=torch.long)
        quantized_xyz = dequantize_xyz(
            dedup.unique_voxel_indices,
            frozen_aabb,
            depth=resolved_depth,
            output_dtype=torch.float32,
            validate_inputs=False,
        )
        octree_code = morton_to_binary(
            dedup.unique_morton_codes,
            depth=resolved_depth,
            dtype=self._feature.dtype,
            validate_inputs=False,
        )

        # Stage all replacements BEFORE committing so any validation error leaves state intact.
        param_attr_map = self.active_param_attr_map
        staged_params: Dict[str, nn.Parameter] = {
            "xyz": nn.Parameter(quantized_xyz.clone(), requires_grad=not bool(freeze_xyz)),
            "feature": nn.Parameter(self._feature.detach()[idx].clone().requires_grad_(True)),
            "scaling_controller": nn.Parameter(
                self._scaling_controller.detach()[idx].clone().requires_grad_(True)
            ),
        }
        if self.use_explicit_rotation:
            assert self._explicit_rotation is not None
            staged_params["explicit_rotation"] = nn.Parameter(
                self._explicit_rotation.detach()[idx].clone().requires_grad_(True)
            )

        staged_opt_updates: List[Tuple[Dict[str, Any], nn.Parameter, nn.Parameter, Optional[Dict[str, Any]]]] = []
        if self.optimizer is not None:
            for group in self.optimizer.param_groups:
                gname = group["name"]
                if gname not in param_attr_map:
                    continue
                old_param = group["params"][0]
                stored_state = self.optimizer.state.get(old_param, None)
                if gname == "xyz" and freeze_xyz:
                    new_state = None
                else:
                    new_state = self._migrate_adam_state_entry(
                        stored_state=stored_state,
                        mode="gather",
                        param_shape_before=tuple(old_param.shape),
                        gather_indices=idx,
                    )
                staged_opt_updates.append((group, old_param, staged_params[gname], new_state))

        staged_buffers: Dict[str, torch.Tensor] = {
            buf_name: getattr(self, buf_name).detach()[idx].clone()
            for buf_name, _, _ in self.ADC_BUFFER_SPECS
        }
        kept_ids = self.gaussian_id.detach()[idx].clone()

        hash_bound_meta = (
            self.entropy_context.get_hash_bound().to_dict()
            if (self.entropy_context is not None and self.entropy_context.has_hash_bound)
            else None
        )
        commit_meta: Dict[str, Any] = {
            "xyz_min": [float(v) for v in frozen_aabb.xyz_min.detach().cpu().tolist()],
            "xyz_max": [float(v) for v in frozen_aabb.xyz_max.detach().cpu().tolist()],
            "voxel_size": [float(v) for v in frozen_aabb.voxel_size.detach().cpu().tolist()],
            "octree_depth": int(resolved_depth),
            "morton_bit_convention": "x_msb_y_mid_z_lsb_per_level",
            "canonical_order": "morton_ascending",
            "dedup_policy": str(policy),
            "freeze_xyz": bool(freeze_xyz),
            "num_before": int(dedup.stats.num_original),
            "num_unique": int(dedup.stats.num_unique_voxels),
            "num_removed": int(dedup.stats.num_duplicate_gaussians),
            "collision_ratio": float(dedup.stats.collision_ratio),
            "hash_bound": hash_bound_meta,
        }

        # Atomic commit phase
        for group, old_param, new_param, new_state in staged_opt_updates:
            if old_param in self.optimizer.state:
                del self.optimizer.state[old_param]
            if new_state is not None:
                self.optimizer.state[new_param] = new_state
            group["params"][0] = new_param
            if group["name"] == "xyz" and freeze_xyz:
                group["lr"] = 0.0

        for name, attr_name in param_attr_map.items():
            setattr(self, attr_name, staged_params[name])
        for buf_name, buf_val in staged_buffers.items():
            setattr(self, buf_name, buf_val)
        self.gaussian_id = kept_ids
        self._id_to_row_cache = None

        self._aabb = frozen_aabb
        self.aabb_update_mode = "frozen"
        self.geometry_committed = True
        self.xyz_frozen = bool(freeze_xyz)
        self._committed_voxel_indices = dedup.unique_voxel_indices.detach().clone()
        self._committed_morton_codes = dedup.unique_morton_codes.detach().clone()
        self._committed_octree_code = octree_code.detach().clone()
        self._geometry_commit_metadata = commit_meta

        self.invalidate_geometry_cache(refresh_aabb=False)
        self._geometry_cache_valid = True
        self.validate_dynamic_state(check_optimizer=(self.optimizer is not None))

        return {
            "num_before": int(dedup.stats.num_original),
            "num_unique": int(dedup.stats.num_unique_voxels),
            "num_removed": int(dedup.stats.num_duplicate_gaussians),
            "collision_ratio": float(dedup.stats.collision_ratio),
            "sorted_keep_indices": idx.clone(),
            "aabb": frozen_aabb,
            "voxel_indices": self._committed_voxel_indices.clone(),
            "morton_codes": self._committed_morton_codes.clone(),
            "octree_code": self._committed_octree_code.clone(),
            "metadata": dict(commit_meta),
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
            new_param_data = new_tensor.detach().clone()
        elif mode == "cat":
            new_param_data = torch.cat((old_param.detach(), new_tensor.detach()), dim=0).clone()
        elif mode == "prune":
            new_param_data = old_param.detach()[keep_mask].clone()
        else:
            raise ValueError(f"Unknown optimizer update mode: {mode}")

        new_param = nn.Parameter(new_param_data.requires_grad_(True))
        new_state = self._migrate_adam_state_entry(
            stored_state=stored_state,
            mode=mode,
            param_shape_before=tuple(old_param.shape),
            ext_tensor=new_tensor,
            keep_mask=keep_mask,
        )
        if old_param in self.optimizer.state:
            del self.optimizer.state[old_param]
        if new_state is not None:
            self.optimizer.state[new_param] = new_state

        group["params"][0] = new_param
        setattr(self, self.active_param_attr_map[group["name"]], new_param)
        return new_param

    @torch.no_grad()
    def replace_tensor_to_optimizer(self, tensor: torch.Tensor, name: str) -> Dict[str, nn.Parameter]:
        """Replace one per-Gaussian registered tensor and reset its Adam moments safely."""
        if self.optimizer is None:
            raise RuntimeError("Optimizer is not initialized.")
        if name not in self.active_param_attr_map:
            raise KeyError(f"'{name}' is not a per-Gaussian parameter group.")
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"tensor must be a torch.Tensor, got {type(tensor).__name__}.")
        if name == "feature":
            expected_cols = self.feat_dim
        elif name == "explicit_rotation":
            expected_cols = self.explicit_rotation_dim
        else:
            expected_cols = 3
        if tuple(tensor.shape) != (self.num_gaussians, expected_cols):
            raise ValueError(
                f"Replacement tensor for '{name}' must have shape ({self.num_gaussians}, {expected_cols}), "
                f"got {tuple(tensor.shape)}."
            )
        if tensor.dtype != torch.float32 or tensor.device != self.device:
            raise ValueError(
                f"Replacement tensor for '{name}' must be float32 on {self.device}, "
                f"got {tensor.dtype} on {tensor.device}."
            )
        if self.num_gaussians > 0 and not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"Replacement tensor for '{name}' contains NaN or Inf values.")

        updated: Dict[str, nn.Parameter] = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                updated[name] = self._update_optimizer_tensor(group, tensor, mode="replace")
        if name == "xyz":
            self.invalidate_geometry_cache()
        self.validate_dynamic_state(check_optimizer=True)
        return updated

    def cat_tensors_to_optimizer(self, tensors_dict: Dict[str, torch.Tensor]) -> Dict[str, nn.Parameter]:
        """Compatibility wrapper delegating to atomic append_gaussians()."""
        if self.optimizer is None:
            raise RuntimeError("Optimizer is not initialized.")
        for req_name in self.active_param_attr_map:
            if req_name not in tensors_dict:
                raise KeyError(f"Missing extension tensor for parameter group '{req_name}'.")
        res = self.append_gaussians(
            new_xyz=tensors_dict["xyz"],
            new_feature=tensors_dict["feature"],
            new_scaling_controller=tensors_dict["scaling_controller"],
            new_rotation=tensors_dict.get("explicit_rotation", None),
        )
        return res["params"]

    def prune_tensors_in_optimizer(self, keep_mask: torch.Tensor) -> Dict[str, nn.Parameter]:
        """Compatibility wrapper delegating to atomic prune_gaussians()."""
        if self.optimizer is None:
            raise RuntimeError("Optimizer is not initialized.")
        res = self.prune_gaussians(keep_mask=keep_mask)
        return res["params"]

    def _build_metadata_config(self) -> Dict[str, Any]:
        cfg: Dict[str, Any] = {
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
        if self.octree_input_centered:
            cfg["octree_input_centered"] = True
        if self.mlp_oct_activation != "relu":
            cfg["mlp_oct_activation"] = self.mlp_oct_activation
            cfg["mlp_oct_leaky_slope"] = self.mlp_oct_leaky_slope
        if not self.use_mlp_scaling:
            cfg["use_mlp_scaling"] = False
        if self.use_explicit_rotation:
            cfg["use_explicit_rotation"] = True
            cfg["rotation_param_mode"] = self.rotation_param_mode
        if self.scale_param_mode != DEFAULT_SCALE_PARAM_MODE:
            cfg["scale_param_mode"] = self.scale_param_mode
        return cfg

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
        payload = {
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
                k: getattr(self, v).detach().cpu().clone()
                for k, v in self.active_param_attr_map.items()
            },
            "mlp_state_dicts": {
                name: {k: v.detach().cpu().clone() for k, v in getattr(self, name).state_dict().items()}
                for name in self.active_mlp_names
            },
            "optimizer": opt_state_cpu,
            "spatial_lr_scale": self.spatial_lr_scale,
            "aabb": (self._aabb.to_dict() if self._aabb is not None else None),
            "adc_state": {
                "buffers": {
                    buf_name: getattr(self, buf_name).detach().cpu().clone()
                    for buf_name, _, _ in self.ADC_BUFFER_SPECS
                },
                "gaussian_id": self.gaussian_id.detach().cpu().clone(),
                "next_gaussian_id": int(self._next_gaussian_id),
            },
        }
        if self.entropy_context is not None:
            payload["entropy_context"] = self.entropy_context.capture_state()
        if self.geometry_committed:
            payload["committed_geometry"] = {
                "geometry_committed": True,
                "xyz_frozen": bool(self.xyz_frozen),
                "voxel_indices": (
                    self._committed_voxel_indices.detach().cpu().clone()
                    if self._committed_voxel_indices is not None
                    else None
                ),
                "morton_codes": (
                    self._committed_morton_codes.detach().cpu().clone()
                    if self._committed_morton_codes is not None
                    else None
                ),
                "metadata": dict(self._geometry_commit_metadata or {}),
            }
        return payload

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
        new_use_mlp_scaling = bool(cfg.get("use_mlp_scaling", True))
        new_use_explicit_rotation = bool(cfg.get("use_explicit_rotation", False))
        new_rotation_param_mode = validate_rotation_param_mode(
            cfg.get("rotation_param_mode", DEFAULT_ROTATION_PARAM_MODE)
        )
        new_scale_param_mode = validate_scale_param_mode(
            cfg.get("scale_param_mode", DEFAULT_SCALE_PARAM_MODE)
        )
        expected_mlp_names = (
            ("mlp_opacity", "mlp_color")
            + (() if new_use_explicit_rotation else ("mlp_rotation",))
            + (("mlp_scaling",) if new_use_mlp_scaling else ())
            + ("mlp_oct",)
        )
        req_param_keys = {"xyz", "feature", "scaling_controller"}
        if new_use_explicit_rotation:
            req_param_keys.add("explicit_rotation")
        if not isinstance(params, dict) or not req_param_keys.issubset(params.keys()):
            raise ValueError(f"Checkpoint missing required 'params' keys: {sorted(req_param_keys)}.")
        if not isinstance(mlp_states, dict) or not set(expected_mlp_names).issubset(mlp_states.keys()):
            raise ValueError(f"Checkpoint missing required 'mlp_state_dicts' keys: {expected_mlp_names}.")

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
        new_octree_input_centered = bool(cfg.get("octree_input_centered", False))
        new_mlp_oct_activation = str(cfg.get("mlp_oct_activation", "relu"))
        new_mlp_oct_leaky_slope = float(cfg.get("mlp_oct_leaky_slope", 0.01))
        rebuild_mlps = (
            new_feat_dim != self.feat_dim
            or new_octree_depth != self.octree_depth
            or new_octree_embedding_dim != self.octree_embedding_dim
            or new_hidden_dim != self.mlp_hidden_dim
            or new_octree_hidden_dim != self.octree_hidden_dim
            or new_num_layers != self.mlp_num_layers
            or new_octree_input_centered != self.octree_input_centered
            or new_mlp_oct_activation != self.mlp_oct_activation
            or not math.isclose(new_mlp_oct_leaky_slope, self.mlp_oct_leaky_slope, rel_tol=1e-6, abs_tol=1e-9)
            or new_use_mlp_scaling != self.use_mlp_scaling
            or new_use_explicit_rotation != self.use_explicit_rotation
            or new_rotation_param_mode != self.rotation_param_mode
        )

        self.feat_dim = new_feat_dim
        self.feat_init_std = float(cfg.get("feat_init_std", self.feat_init_std))
        self.scale_xyz_lr_by_extent = bool(cfg.get("scale_xyz_lr_by_extent", self.scale_xyz_lr_by_extent))
        self.octree_depth = new_octree_depth
        self.octree_embedding_dim = new_octree_embedding_dim
        self.mlp_hidden_dim = new_hidden_dim
        self.octree_hidden_dim = new_octree_hidden_dim
        self.mlp_num_layers = new_num_layers
        self.octree_input_centered = new_octree_input_centered
        self.mlp_oct_activation = new_mlp_oct_activation
        self.mlp_oct_leaky_slope = new_mlp_oct_leaky_slope
        self.use_mlp_scaling = new_use_mlp_scaling
        self.use_explicit_rotation = new_use_explicit_rotation
        self.rotation_param_mode = new_rotation_param_mode
        self.scale_param_mode = new_scale_param_mode
        raw_pe_cfg = cfg.get("positional_encoding", cfg.get("pos_encoding_mode", self.pos_encoding_mode))
        self.pos_encoding_mode = normalize_pos_encoding_mode(str(raw_pe_cfg))
        self.aabb_update_mode = str(cfg.get("aabb_update_mode", self.aabb_update_mode))
        self.aabb_oob_policy = str(cfg.get("aabb_oob_policy", self.aabb_oob_policy))
        self.spatial_lr_scale = float(model_state.get("spatial_lr_scale", 1.0))

        if rebuild_mlps:
            self._init_decoder_mlps()

        for name in self.active_mlp_names:
            getattr(self, name).load_state_dict(mlp_states[name], strict=True)

        ec_payload = model_state.get("entropy_context")
        if ec_payload is not None:
            ec_cfg = SmolEntropyContextConfig.from_dict(ec_payload["config"])
            ctx = SmolEntropyContextModel(config=ec_cfg, device=self.device)
            ctx.restore_state(ec_payload)
            self.entropy_context = ctx
        else:
            self.entropy_context = None

        committed_geo = model_state.get("committed_geometry")
        if isinstance(committed_geo, dict) and committed_geo.get("geometry_committed", False):
            self.geometry_committed = True
            self.xyz_frozen = bool(committed_geo.get("xyz_frozen", True))
            v_idx = committed_geo.get("voxel_indices")
            m_codes = committed_geo.get("morton_codes")
            self._committed_voxel_indices = (
                v_idx.to(device=self.device, dtype=torch.int64).clone()
                if v_idx is not None
                else None
            )
            self._committed_morton_codes = (
                m_codes.to(device=self.device, dtype=torch.int64).clone()
                if m_codes is not None
                else None
            )
            self._committed_octree_code = (
                morton_to_binary(
                    self._committed_morton_codes,
                    depth=self.octree_depth,
                    dtype=torch.float32,
                    validate_inputs=False,
                )
                if self._committed_morton_codes is not None
                else None
            )
            self._geometry_commit_metadata = dict(committed_geo.get("metadata") or {})
        else:
            self.geometry_committed = False
            self.xyz_frozen = False
            self._committed_voxel_indices = None
            self._committed_morton_codes = None
            self._committed_octree_code = None
            self._geometry_commit_metadata = None

        self._xyz = nn.Parameter(
            params["xyz"].to(device=self.device, dtype=torch.float32),
            requires_grad=not self.xyz_frozen,
        )
        self._feature = nn.Parameter(
            params["feature"].to(device=self.device, dtype=torch.float32).requires_grad_(True)
        )
        self._scaling_controller = nn.Parameter(
            params["scaling_controller"].to(device=self.device, dtype=torch.float32).requires_grad_(True)
        )
        if self.use_explicit_rotation:
            self._explicit_rotation = nn.Parameter(
                params["explicit_rotation"].to(device=self.device, dtype=torch.float32).requires_grad_(True)
            )
        else:
            self._explicit_rotation = None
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
                    name: self._build_lr_scheduler(cfg_item)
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

        adc_payload = model_state.get("adc_state")
        if isinstance(adc_payload, dict) and isinstance(adc_payload.get("buffers"), dict):
            buf_dict = adc_payload["buffers"]
            n_pts = self.num_gaussians
            for buf_name, cols, buf_dtype in self.ADC_BUFFER_SPECS:
                if buf_name in buf_dict:
                    val = buf_dict[buf_name].to(device=self.device, dtype=buf_dtype).clone()
                    if tuple(val.shape) != (n_pts, cols):
                        raise ValueError(
                            f"Checkpoint adc_state buffer '{buf_name}' shape {tuple(val.shape)} != ({n_pts}, {cols})."
                        )
                    setattr(self, buf_name, val)
                else:
                    setattr(
                        self,
                        buf_name,
                        self._make_default_adc_buffer(buf_name, n_pts, created_iter=0),
                    )
            if "gaussian_id" in adc_payload:
                gid_val = adc_payload["gaussian_id"].to(device=self.device, dtype=torch.int64).clone()
                if tuple(gid_val.shape) != (n_pts,):
                    raise ValueError(
                        f"Checkpoint adc_state 'gaussian_id' shape {tuple(gid_val.shape)} != ({n_pts},)."
                    )
                self.gaussian_id = gid_val
            else:
                self.gaussian_id = torch.arange(n_pts, dtype=torch.int64, device=self.device)
            default_next_id = (int(self.gaussian_id.max().item()) + 1) if n_pts > 0 else 0
            self._next_gaussian_id = int(adc_payload.get("next_gaussian_id", default_next_id))
            self._id_to_row_cache = None
        else:
            self.init_adc_state(self.num_gaussians)

        self.invalidate_geometry_cache(refresh_aabb=False)
        self.validate_dynamic_state(check_optimizer=(self.optimizer is not None))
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
        for name in self.active_mlp_names:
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
            or bool(cfg.get("use_mlp_scaling", True)) != self.use_mlp_scaling
            or bool(cfg.get("use_explicit_rotation", False)) != self.use_explicit_rotation
        ):
            raise ValueError(f"MLP architecture config mismatch when loading {path}: {cfg}.")
        for name in self.active_mlp_names:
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
        self.init_adc_state(self.num_gaussians)
        self.invalidate_geometry_cache(refresh_aabb=False)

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
