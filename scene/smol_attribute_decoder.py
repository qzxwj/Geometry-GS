#
# Smol-GS Formal Attribute Prediction Networks (Step 3.3)
#
# Implements the five MLPs defined in Smol-GS v3 (arXiv:2512.00850v3)
# Sec. 3.2-3.3 & Appendix A.4 Table A6:
#   - mlp_opacity, mlp_color, mlp_rotation, mlp_scaling, mlp_oct
# plus viewing information, augmented feature construction, and attribute decoding.
#
# Note on engineering assumptions (documented in docs/step3_2_decoder_design.md):
#   1. Table A6 "Layers = 3" is implemented as 3 nn.Linear layers (2 hidden layers).
#   2. Augmented feature concatenation order strictly follows Eq. (2):
#      [abstract_feature, view_direction, view_distance, octree_embedding].
#   3. MLP weights use PyTorch default initialization (Kaiming Uniform).
#

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn


def build_mlp(
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    num_layers: int = 3,
    output_activation: Optional[nn.Module] = None,
    activation: str = "relu",
    leaky_slope: float = 0.01,
) -> nn.Sequential:
    """Build an MLP with ReLU or LeakyReLU hidden activations and an optional output activation.

    Uses PyTorch default parameter initialization (Kaiming Uniform for Linear layers).
    When num_layers=3 (default, Table A6 assumption), constructs:
        Linear(in_dim, hidden_dim) -> Act ->
        Linear(hidden_dim, hidden_dim) -> Act ->
        Linear(hidden_dim, out_dim) [-> output_activation]
    """
    if in_dim <= 0:
        raise ValueError(f"in_dim must be positive, got {in_dim}.")
    if hidden_dim <= 0:
        raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")
    if out_dim <= 0:
        raise ValueError(f"out_dim must be positive, got {out_dim}.")
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}.")
    if activation not in ("relu", "leaky_relu"):
        raise ValueError(f"activation must be 'relu' or 'leaky_relu', got {activation!r}.")
    if not math.isfinite(float(leaky_slope)) or float(leaky_slope) <= 0.0:
        raise ValueError(f"leaky_slope must be finite and > 0, got {leaky_slope}.")

    def _make_act() -> nn.Module:
        if activation == "leaky_relu":
            return nn.LeakyReLU(negative_slope=float(leaky_slope), inplace=False)
        return nn.ReLU(inplace=False)

    layers: List[nn.Module] = []
    if num_layers == 1:
        layers.append(nn.Linear(in_dim, out_dim))
    else:
        layers.append(nn.Linear(in_dim, hidden_dim))
        layers.append(_make_act())
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(_make_act())
        layers.append(nn.Linear(hidden_dim, out_dim))

    if output_activation is not None:
        layers.append(output_activation)
    return nn.Sequential(*layers)


def compute_viewing_information(
    xyz: torch.Tensor,
    camera_center: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute viewing direction and distance following Smol-GS v3 Sec. 3.3 Eq. (2).

    Both xyz and Camera.camera_center (scene/cameras.py) reside in world coordinates.
    Direction points from each Gaussian center toward the camera center:
        delta = camera_center - xyz
        distance = sqrt(||delta||_2^2 + eps^2)
        direction = delta / distance

    Using sqrt(norm^2 + eps^2) prevents division-by-zero and avoids singular NaN
    gradients when xyz == camera_center, while leaving normal distances unchanged
    within float32 precision.
    """
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"xyz must have shape [M, 3], got {tuple(xyz.shape)}.")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}.")

    if camera_center.ndim == 1 and camera_center.shape[0] == 3:
        cam_pos = camera_center.unsqueeze(0)
    elif camera_center.ndim == 2 and camera_center.shape == (1, 3):
        cam_pos = camera_center
    else:
        raise ValueError(
            f"camera_center must have shape [3] or [1, 3], got {tuple(camera_center.shape)}."
        )
    if cam_pos.device != xyz.device:
        raise ValueError(
            f"camera_center device ({cam_pos.device}) must match xyz device ({xyz.device})."
        )

    cam_pos = cam_pos.to(dtype=xyz.dtype)
    if xyz.shape[0] == 0:
        return (
            torch.empty((0, 3), dtype=xyz.dtype, device=xyz.device),
            torch.empty((0, 1), dtype=xyz.dtype, device=xyz.device),
        )

    delta = cam_pos - xyz
    sq_norm = torch.sum(delta * delta, dim=-1, keepdim=True)
    view_distance = torch.sqrt(sq_norm + eps * eps)
    view_direction = delta / view_distance
    return view_direction, view_distance


def normalize_quaternions_safe(
    raw_rotation: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Safely L2-normalize raw quaternions [M, 4] for GaussianRasterizer.

    The bundled CUDA rasterizer (forward.cu:L129, backward.cu:L281,L340) has
    internal quaternion normalization commented out, so external normalization
    is required. When ||raw_rotation|| < eps, falls back to unit quaternion
    [1, 0, 0, 0] via torch.where to avoid 0/0 forward/backward NaN.
    """
    if raw_rotation.ndim != 2 or raw_rotation.shape[1] != 4:
        raise ValueError(
            f"raw_rotation must have shape [M, 4], got {tuple(raw_rotation.shape)}."
        )
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}.")

    if raw_rotation.shape[0] == 0:
        return torch.empty((0, 4), dtype=raw_rotation.dtype, device=raw_rotation.device)

    norms = torch.linalg.norm(raw_rotation, dim=-1, keepdim=True)
    is_degenerate = norms < eps
    fallback = torch.zeros_like(raw_rotation)
    fallback[..., 0] = 1.0
    safe_raw = torch.where(is_degenerate, fallback, raw_rotation)
    safe_norms = torch.linalg.norm(safe_raw, dim=-1, keepdim=True)
    return safe_raw / safe_norms


def build_augmented_feature(
    abstract_feature: torch.Tensor,
    view_direction: torch.Tensor,
    view_distance: torch.Tensor,
    octree_embedding: torch.Tensor,
) -> torch.Tensor:
    """Concatenate augmented feature f* strictly in Smol-GS v3 Eq. (2) order:

        f* = concat(abstract_feature, view_direction, view_distance, octree_embedding)
    """
    inputs = (
        ("abstract_feature", abstract_feature),
        ("view_direction", view_direction),
        ("view_distance", view_distance),
        ("octree_embedding", octree_embedding),
    )
    for name, tensor in inputs:
        if tensor.ndim != 2:
            raise ValueError(f"{name} must be 2D, got shape {tuple(tensor.shape)}.")

    num_gaussians = abstract_feature.shape[0]
    device = abstract_feature.device
    for name, tensor in inputs[1:]:
        if tensor.shape[0] != num_gaussians:
            raise ValueError(
                f"Batch size mismatch for {name}: expected {num_gaussians}, got {tensor.shape[0]}."
            )
        if tensor.device != device:
            raise ValueError(
                f"Device mismatch for {name}: expected {device}, got {tensor.device}."
            )

    if view_direction.shape[1] != 3:
        raise ValueError(
            f"view_direction must have shape [M, 3], got {tuple(view_direction.shape)}."
        )
    if view_distance.shape[1] != 1:
        raise ValueError(
            f"view_distance must have shape [M, 1], got {tuple(view_distance.shape)}."
        )

    return torch.cat(
        [abstract_feature, view_direction, view_distance, octree_embedding],
        dim=-1,
    )


class SmolAttributeDecoder(nn.Module):
    """Formal attribute prediction networks for Smol-GS v3 (Sec. 3.2-3.3, Table A6).

    Owns the five independent MLPs:
      - mlp_opacity:  [M, D_aug] -> [M, 1] (ReLU hidden, Tanh output)
      - mlp_color:    [M, D_aug] -> [M, 3] (ReLU hidden, Sigmoid output)
      - mlp_rotation: [M, D_aug] -> [M, 4] (ReLU hidden, None output)
      - mlp_scaling:  [M, D_aug] -> [M, 3] (ReLU hidden, None output)
      - mlp_oct:      [M, 3*R]   -> [M, n_oct] (ReLU hidden, None output)
    where D_aug = feature_dim + 3 + 1 + octree_embedding_dim (default 20).
    """

    VIEW_DIRECTION_DIM = 3
    VIEW_DISTANCE_DIM = 1
    POS_ENCODING_MODES = ("zero_placeholder", "octree_code")
    MLP_NAMES = (
        "mlp_opacity",
        "mlp_color",
        "mlp_rotation",
        "mlp_scaling",
        "mlp_oct",
    )
    MLP_NAMES_NO_SCALING = (
        "mlp_opacity",
        "mlp_color",
        "mlp_rotation",
        "mlp_oct",
    )

    def __init__(
        self,
        feature_dim: int = 8,
        octree_depth: int = 16,
        octree_embedding_dim: int = 8,
        attribute_hidden_dim: int = 128,
        octree_hidden_dim: int = 64,
        mlp_num_layers: int = 3,
        view_eps: float = 1e-6,
        quat_eps: float = 1e-8,
        octree_input_centered: bool = False,
        mlp_oct_bias_init: Optional[float] = None,
        mlp_oct_activation: str = "relu",
        mlp_oct_leaky_slope: float = 0.01,
        use_mlp_scaling: bool = True,
        use_mlp_rotation: bool = True,
        explicit_rotation_mode: str = "quat",
    ):
        super().__init__()
        if feature_dim <= 0:
            raise ValueError(f"feature_dim must be positive, got {feature_dim}.")
        if octree_depth <= 0:
            raise ValueError(f"octree_depth must be positive, got {octree_depth}.")
        if octree_embedding_dim <= 0:
            raise ValueError(
                f"octree_embedding_dim must be positive, got {octree_embedding_dim}."
            )
        if attribute_hidden_dim <= 0:
            raise ValueError(
                f"attribute_hidden_dim must be positive, got {attribute_hidden_dim}."
            )
        if octree_hidden_dim <= 0:
            raise ValueError(f"octree_hidden_dim must be positive, got {octree_hidden_dim}.")
        if mlp_num_layers < 1:
            raise ValueError(f"mlp_num_layers must be >= 1, got {mlp_num_layers}.")
        if view_eps <= 0.0:
            raise ValueError(f"view_eps must be positive, got {view_eps}.")
        if quat_eps <= 0.0:
            raise ValueError(f"quat_eps must be positive, got {quat_eps}.")
        if mlp_oct_activation not in ("relu", "leaky_relu"):
            raise ValueError(
                f"mlp_oct_activation must be 'relu' or 'leaky_relu', got {mlp_oct_activation!r}."
            )
        if not math.isfinite(float(mlp_oct_leaky_slope)) or float(mlp_oct_leaky_slope) <= 0.0:
            raise ValueError(
                f"mlp_oct_leaky_slope must be finite and > 0, got {mlp_oct_leaky_slope}."
            )
        if mlp_oct_bias_init is not None and not math.isfinite(float(mlp_oct_bias_init)):
            raise ValueError(
                f"mlp_oct_bias_init must be finite when set, got {mlp_oct_bias_init}."
            )

        self.feature_dim = int(feature_dim)
        self.octree_depth = int(octree_depth)
        self.octree_embedding_dim = int(octree_embedding_dim)
        self.attribute_hidden_dim = int(attribute_hidden_dim)
        self.octree_hidden_dim = int(octree_hidden_dim)
        self.mlp_num_layers = int(mlp_num_layers)
        self.view_eps = float(view_eps)
        self.quat_eps = float(quat_eps)
        self.octree_input_centered = bool(octree_input_centered)
        self.mlp_oct_activation = str(mlp_oct_activation)
        if explicit_rotation_mode not in ("quat", "rodrigues_rp"):
            raise ValueError(
                f"Unsupported explicit_rotation_mode {explicit_rotation_mode!r}; expected 'quat' or 'rodrigues_rp'."
            )
        self.mlp_oct_leaky_slope = float(mlp_oct_leaky_slope)
        self.use_mlp_scaling = bool(use_mlp_scaling)
        self.use_mlp_rotation = bool(use_mlp_rotation)
        self.explicit_rotation_mode = str(explicit_rotation_mode)

        # Derived dimensions (never independently hardcoded)
        self.octree_code_dim = 3 * self.octree_depth
        self.augmented_feature_dim = (
            self.feature_dim
            + self.VIEW_DIRECTION_DIM
            + self.VIEW_DISTANCE_DIM
            + self.octree_embedding_dim
        )

        # Four independent attribute MLPs (Table A6)
        self.mlp_opacity = build_mlp(
            in_dim=self.augmented_feature_dim,
            hidden_dim=self.attribute_hidden_dim,
            out_dim=1,
            num_layers=self.mlp_num_layers,
            output_activation=nn.Tanh(),
        )
        self.mlp_color = build_mlp(
            in_dim=self.augmented_feature_dim,
            hidden_dim=self.attribute_hidden_dim,
            out_dim=3,
            num_layers=self.mlp_num_layers,
            output_activation=nn.Sigmoid(),
        )
        if self.use_mlp_rotation:
            self.mlp_rotation: Optional[nn.Module] = build_mlp(
                in_dim=self.augmented_feature_dim,
                hidden_dim=self.attribute_hidden_dim,
                out_dim=4,
                num_layers=self.mlp_num_layers,
                output_activation=None,
            )
        else:
            self.mlp_rotation = None
        if self.use_mlp_scaling:
            self.mlp_scaling: Optional[nn.Module] = build_mlp(
                in_dim=self.augmented_feature_dim,
                hidden_dim=self.attribute_hidden_dim,
                out_dim=3,
                num_layers=self.mlp_num_layers,
                output_activation=None,
            )
        else:
            self.mlp_scaling = None

        # Octree positional encoding MLP (Table A6)
        self.mlp_oct = build_mlp(
            in_dim=self.octree_code_dim,
            hidden_dim=self.octree_hidden_dim,
            out_dim=self.octree_embedding_dim,
            num_layers=self.mlp_num_layers,
            output_activation=None,
            activation=self.mlp_oct_activation,
            leaky_slope=self.mlp_oct_leaky_slope,
        )
        if mlp_oct_bias_init is not None:
            bias_val = float(mlp_oct_bias_init)
            linear_layers = [m for m in self.mlp_oct if isinstance(m, nn.Linear)]
            with torch.no_grad():
                for layer in linear_layers[:-1]:
                    if layer.bias is not None:
                        layer.bias.fill_(bias_val)

    @property
    def active_mlp_names(self) -> Tuple[str, ...]:
        names: List[str] = ["mlp_opacity", "mlp_color"]
        if self.use_mlp_rotation:
            names.append("mlp_rotation")
        if self.use_mlp_scaling:
            names.append("mlp_scaling")
        names.append("mlp_oct")
        return tuple(names)

    def get_config(self) -> Dict[str, Any]:
        cfg: Dict[str, Any] = {
            "feature_dim": self.feature_dim,
            "octree_depth": self.octree_depth,
            "octree_code_dim": self.octree_code_dim,
            "octree_embedding_dim": self.octree_embedding_dim,
            "view_direction_dim": self.VIEW_DIRECTION_DIM,
            "view_distance_dim": self.VIEW_DISTANCE_DIM,
            "augmented_feature_dim": self.augmented_feature_dim,
            "attribute_hidden_dim": self.attribute_hidden_dim,
            "octree_hidden_dim": self.octree_hidden_dim,
            "mlp_num_layers": self.mlp_num_layers,
            "view_eps": self.view_eps,
            "quat_eps": self.quat_eps,
        }
        if self.octree_input_centered:
            cfg["octree_input_centered"] = True
        if self.mlp_oct_activation != "relu":
            cfg["mlp_oct_activation"] = self.mlp_oct_activation
            cfg["mlp_oct_leaky_slope"] = self.mlp_oct_leaky_slope
        if not self.use_mlp_scaling:
            cfg["use_mlp_scaling"] = False
        if not self.use_mlp_rotation:
            cfg["use_mlp_rotation"] = False
            cfg["explicit_rotation_mode"] = self.explicit_rotation_mode
        return cfg

    def count_parameters(self) -> Dict[str, int]:
        counts = {
            name: sum(p.numel() for p in getattr(self, name).parameters())
            for name in self.active_mlp_names
        }
        counts["total"] = sum(counts.values())
        return counts

    def encode_octree_code(
        self,
        octree_code: torch.Tensor,
        validate_binary: bool = False,
    ) -> torch.Tensor:
        """Encode 3R-bit binary octree code [M, 3*R] into [M, octree_embedding_dim]."""
        if octree_code.ndim != 2 or octree_code.shape[1] != self.octree_code_dim:
            raise ValueError(
                f"octree_code must have shape [M, {self.octree_code_dim}], "
                f"got {tuple(octree_code.shape)}."
            )

        ref_param = next(self.mlp_oct.parameters())
        if octree_code.device != ref_param.device:
            raise ValueError(
                f"octree_code device ({octree_code.device}) must match mlp_oct device "
                f"({ref_param.device})."
            )

        code_float = octree_code.to(dtype=ref_param.dtype)
        if not torch.isfinite(code_float).all():
            raise ValueError("octree_code contains NaN or Inf values.")
        if validate_binary and octree_code.shape[0] > 0:
            is_binary = torch.all((code_float == 0.0) | (code_float == 1.0))
            if not bool(is_binary.item()):
                raise ValueError("octree_code must contain only binary values {0, 1}.")

        if octree_code.shape[0] == 0:
            return torch.empty(
                (0, self.octree_embedding_dim),
                dtype=ref_param.dtype,
                device=ref_param.device,
            )

        if self.octree_input_centered:
            code_float = code_float * 2.0 - 1.0

        return self.mlp_oct(code_float)

    def resolve_octree_embedding(
        self,
        num_gaussians: int,
        dtype: torch.dtype,
        device: torch.device,
        pos_encoding_mode: str = "zero_placeholder",
        octree_code: Optional[torch.Tensor] = None,
        octree_embedding: Optional[torch.Tensor] = None,
        validate_binary_code: bool = False,
    ) -> Tuple[torch.Tensor, bool]:
        """Resolve octree_embedding under either 'zero_placeholder' or 'octree_code' mode.

        In 'zero_placeholder' mode (Step 3 training default), explicitly bypasses
        self.mlp_oct and returns an all-zero [M, octree_embedding_dim] tensor so
        mlp_oct is not driven by bias terms on zero inputs.
        """
        if pos_encoding_mode not in self.POS_ENCODING_MODES:
            raise ValueError(
                f"Unsupported pos_encoding_mode {pos_encoding_mode!r}; "
                f"expected one of {self.POS_ENCODING_MODES}."
            )
        if octree_code is not None and octree_embedding is not None:
            raise ValueError("octree_code and octree_embedding are mutually exclusive.")

        if pos_encoding_mode == "zero_placeholder":
            if octree_code is not None:
                raise ValueError(
                    "octree_code must be None when pos_encoding_mode='zero_placeholder'."
                )
            if octree_embedding is not None:
                if (
                    octree_embedding.ndim != 2
                    or octree_embedding.shape != (num_gaussians, self.octree_embedding_dim)
                ):
                    raise ValueError(
                        "octree_embedding must have shape "
                        f"({num_gaussians}, {self.octree_embedding_dim}), "
                        f"got {tuple(octree_embedding.shape)}."
                    )
                if octree_embedding.device != device:
                    raise ValueError(
                        f"octree_embedding device ({octree_embedding.device}) must match {device}."
                    )
                return octree_embedding.to(dtype=dtype), False

            return (
                torch.zeros((num_gaussians, self.octree_embedding_dim), dtype=dtype, device=device),
                False,
            )

        # pos_encoding_mode == "octree_code"
        if octree_embedding is not None:
            raise ValueError(
                "octree_embedding cannot be provided directly when pos_encoding_mode='octree_code'."
            )
        if octree_code is None:
            raise ValueError(
                "octree_code must be provided when pos_encoding_mode='octree_code'."
            )
        if octree_code.shape[0] != num_gaussians:
            raise ValueError(
                f"octree_code batch size mismatch: expected {num_gaussians}, "
                f"got {octree_code.shape[0]}."
            )
        return (
            self.encode_octree_code(octree_code, validate_binary=validate_binary_code).to(
                dtype=dtype
            ),
            True,
        )

    def decode_attributes(
        self,
        xyz: torch.Tensor,
        abstract_feature: torch.Tensor,
        scaling_controller: torch.Tensor,
        camera_center: torch.Tensor,
        pos_encoding_mode: str = "zero_placeholder",
        octree_code: Optional[torch.Tensor] = None,
        octree_embedding: Optional[torch.Tensor] = None,
        scaling_controller_is_log: bool = False,
        validate_scaling_controller: bool = True,
        validate_binary_code: bool = False,
        return_debug: bool = False,
        explicit_rotation: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Decode Gaussian attributes (color, opacity, rotation, scaling) from Abstract Gaussians."""
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(f"xyz must have shape [M, 3], got {tuple(xyz.shape)}.")
        if abstract_feature.ndim != 2 or abstract_feature.shape[1] != self.feature_dim:
            raise ValueError(
                f"abstract_feature must have shape [M, {self.feature_dim}], "
                f"got {tuple(abstract_feature.shape)}."
            )
        if scaling_controller.ndim != 2 or scaling_controller.shape[1] != 3:
            raise ValueError(
                f"scaling_controller must have shape [M, 3], got {tuple(scaling_controller.shape)}."
            )

        num_gaussians = xyz.shape[0]
        if abstract_feature.shape[0] != num_gaussians:
            raise ValueError(
                f"abstract_feature batch size ({abstract_feature.shape[0]}) "
                f"must match xyz ({num_gaussians})."
            )
        if scaling_controller.shape[0] != num_gaussians:
            raise ValueError(
                f"scaling_controller batch size ({scaling_controller.shape[0]}) "
                f"must match xyz ({num_gaussians})."
            )
        if not self.use_mlp_rotation:
            exp_rot_dim = 3 if self.explicit_rotation_mode == "rodrigues_rp" else 4
            if explicit_rotation is None:
                raise ValueError(
                    f"explicit_rotation [M, {exp_rot_dim}] must be provided when use_mlp_rotation=False."
                )
            if explicit_rotation.ndim != 2 or explicit_rotation.shape != (num_gaussians, exp_rot_dim):
                raise ValueError(
                    f"explicit_rotation must have shape ({num_gaussians}, {exp_rot_dim}), "
                    f"got {tuple(explicit_rotation.shape)}."
                )
            if explicit_rotation.device != xyz.device:
                raise ValueError(
                    f"explicit_rotation device ({explicit_rotation.device}) must match xyz device ({xyz.device})."
                )

        model_device = next(self.mlp_opacity.parameters()).device
        for name, tensor in (
            ("xyz", xyz),
            ("abstract_feature", abstract_feature),
            ("scaling_controller", scaling_controller),
        ):
            if tensor.device != model_device:
                raise ValueError(
                    f"{name} device ({tensor.device}) must match decoder device ({model_device})."
                )

        if scaling_controller_is_log:
            s_ctrl = torch.exp(scaling_controller)
        else:
            s_ctrl = scaling_controller
            if validate_scaling_controller and num_gaussians > 0:
                if not bool(torch.all(s_ctrl > 0.0).item()):
                    raise ValueError(
                        "scaling_controller must be strictly positive when scaling_controller_is_log=False."
                    )

        view_direction, view_distance = compute_viewing_information(
            xyz=xyz,
            camera_center=camera_center,
            eps=self.view_eps,
        )
        octree_emb, used_mlp_oct = self.resolve_octree_embedding(
            num_gaussians=num_gaussians,
            dtype=abstract_feature.dtype,
            device=model_device,
            pos_encoding_mode=pos_encoding_mode,
            octree_code=octree_code,
            octree_embedding=octree_embedding,
            validate_binary_code=validate_binary_code,
        )
        augmented_feature = build_augmented_feature(
            abstract_feature=abstract_feature,
            view_direction=view_direction,
            view_distance=view_distance,
            octree_embedding=octree_emb,
        )

        if num_gaussians == 0:
            empty_color = torch.empty((0, 3), dtype=abstract_feature.dtype, device=model_device)
            empty_opacity = torch.empty((0, 1), dtype=abstract_feature.dtype, device=model_device)
            empty_rotation = torch.empty((0, 4), dtype=abstract_feature.dtype, device=model_device)
            empty_scaling = torch.empty((0, 3), dtype=abstract_feature.dtype, device=model_device)
            result: Dict[str, Any] = {
                "color": empty_color,
                "opacity": empty_opacity,
                "rotation": empty_rotation,
                "scaling": empty_scaling,
            }
            if return_debug:
                result["debug"] = {
                    "view_direction": view_direction.detach(),
                    "view_distance": view_distance.detach(),
                    "octree_embedding": octree_emb.detach(),
                    "augmented_feature": augmented_feature.detach(),
                    "raw_opacity": empty_opacity.detach(),
                    "raw_rotation": (empty_rotation.detach() if self.use_mlp_rotation else None),
                    "raw_scaling": (empty_scaling.detach() if self.use_mlp_scaling else None),
                    "pos_encoding_mode": pos_encoding_mode,
                    "used_mlp_oct": used_mlp_oct,
                }
            return result

        # Eq. (3): o = |MLP_o(f*)| (MLP_o already ends with nn.Tanh; no negative culling)
        raw_opacity = self.mlp_opacity(augmented_feature)
        opacity = torch.abs(raw_opacity)

        # Eq. (3): c = MLP_c(f*) (MLP_c already ends with nn.Sigmoid)
        color = self.mlp_color(augmented_feature)

        if self.use_mlp_rotation:
            assert self.mlp_rotation is not None
            # Eq. (3)-(4): r = MLP_r(f*), externally L2-normalized for CUDA rasterizer
            raw_rotation: Optional[torch.Tensor] = self.mlp_rotation(augmented_feature)
            rotation = normalize_quaternions_safe(raw_rotation, eps=self.quat_eps)
        else:
            assert explicit_rotation is not None
            raw_rotation = None
            if self.explicit_rotation_mode == "rodrigues_rp":
                ones = torch.ones(
                    (explicit_rotation.shape[0], 1),
                    dtype=explicit_rotation.dtype,
                    device=explicit_rotation.device,
                )
                rotation = normalize_quaternions_safe(
                    torch.cat([ones, explicit_rotation], dim=-1),
                    eps=self.quat_eps,
                )
            else:
                rotation = normalize_quaternions_safe(explicit_rotation, eps=self.quat_eps)

        if self.use_mlp_scaling:
            assert self.mlp_scaling is not None
            # Eq. (3): s* = s * sigmoid(MLP_s(f*)) (MLP_s has no output activation).
            # Clamp raw logits and enforce a positive + aspect-ratio floor (<= 500:1) while strictly
            # preserving 0 < scaling <= s_ctrl so rank-1 needle Gaussians cannot trigger 1e7+ gradients.
            raw_scaling: Optional[torch.Tensor] = torch.clamp(
                self.mlp_scaling(augmented_feature), min=-10.0, max=10.0
            )
            scaling = s_ctrl * torch.sigmoid(raw_scaling)
            max_axis = scaling.detach().max(dim=-1, keepdim=True).values
            aniso_floor = max_axis * (1.0 / 500.0)
            min_scale = torch.minimum(
                s_ctrl, torch.maximum(aniso_floor, torch.full_like(s_ctrl, 1e-6))
            )
            scaling = torch.maximum(scaling, min_scale)
        else:
            # Step 1: MLP_s removed; stored/decoded scale directly equals rendered physical scale.
            raw_scaling = None
            scaling = s_ctrl

        result = {
            "color": color,
            "opacity": opacity,
            "rotation": rotation,
            "scaling": scaling,
        }
        if return_debug:
            # Detach all debug tensors so callers never retain unintended autograd graphs
            result["debug"] = {
                "view_direction": view_direction.detach(),
                "view_distance": view_distance.detach(),
                "octree_embedding": octree_emb.detach(),
                "augmented_feature": augmented_feature.detach(),
                "raw_opacity": raw_opacity.detach(),
                "raw_rotation": (raw_rotation.detach() if raw_rotation is not None else None),
                "raw_scaling": (raw_scaling.detach() if raw_scaling is not None else None),
                "pos_encoding_mode": pos_encoding_mode,
                "used_mlp_oct": used_mlp_oct,
            }
        return result

    def forward(
        self,
        xyz: torch.Tensor,
        abstract_feature: torch.Tensor,
        scaling_controller: torch.Tensor,
        camera_center: torch.Tensor,
        pos_encoding_mode: str = "zero_placeholder",
        octree_code: Optional[torch.Tensor] = None,
        octree_embedding: Optional[torch.Tensor] = None,
        scaling_controller_is_log: bool = False,
        validate_scaling_controller: bool = True,
        validate_binary_code: bool = False,
        return_debug: bool = False,
        explicit_rotation: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        return self.decode_attributes(
            xyz=xyz,
            abstract_feature=abstract_feature,
            scaling_controller=scaling_controller,
            camera_center=camera_center,
            pos_encoding_mode=pos_encoding_mode,
            octree_code=octree_code,
            octree_embedding=octree_embedding,
            scaling_controller_is_log=scaling_controller_is_log,
            validate_scaling_controller=validate_scaling_controller,
            validate_binary_code=validate_binary_code,
            return_debug=return_debug,
            explicit_rotation=explicit_rotation,
        )
