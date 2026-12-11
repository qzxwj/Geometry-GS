"""Exact Sigma-invariant joint scale & rotation canonicalization for Smol-GS / Geometry-GS.

Addresses the 48-fold geometric representation redundancy of 3D Gaussian covariance:
    Sigma = R diag(s1^2, s2^2, s3^2) R^T

where 6 axis permutations x 4 proper axis sign flips (chiral octahedral group O subset SO(3))
x 2 quaternion double-cover signs (+q / -q) produce the exact same covariance matrix Sigma.

In Smol-GS, rotations are decoded by a shared MLP_r(f*) rather than stored per-Gaussian.
Optimizing directly in hard-clamped canonical (l1, d12, d23) from step 0 hits a zero-gradient
rotation deadlock at isotropic boundaries (s_i = s_j => dSigma/dR = 0). Instead, we optimize
freely in unordered log-scales during Stages 1-3a and apply a one-shot exact Sigma-invariant
joint canonicalization + fast pure-MLP covariance-weighted distillation before Stage 4 coding.
"""

from __future__ import annotations

import copy
import math
import time
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from scene.smol_attribute_decoder import (
    build_augmented_feature,
    compute_viewing_information,
    normalize_quaternions_safe,
)
from utils.smol_adc import quaternion_to_rotation_matrix
from utils.smol_quantization import (
    DEFAULT_CANONICAL_MAX_ANISO_RATIO,
    project_canonical_scale_raw,
)

if TYPE_CHECKING:
    from scene.smol_gaussian_model import SmolGaussianModel


PERM_ORDER: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)

SUPPORTED_ROTATION_CANON_MODES: Tuple[str, ...] = ("canonical_qw_max", "min_angle")


def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product for [..., 4] quaternions in (w, x, y, z) convention."""
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def _rotmat_to_quat_single(rot: torch.Tensor) -> torch.Tensor:
    """Convert a single [3, 3] proper rotation matrix (det=+1) to unit quaternion (w, x, y, z)."""
    r00, r01, r02 = float(rot[0, 0]), float(rot[0, 1]), float(rot[0, 2])
    r10, r11, r12 = float(rot[1, 0]), float(rot[1, 1]), float(rot[1, 2])
    r20, r21, r22 = float(rot[2, 0]), float(rot[2, 1]), float(rot[2, 2])
    trace = r00 + r11 + r22
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (r21 - r12) / s
        y = (r02 - r20) / s
        z = (r10 - r01) / s
    elif r00 > r11 and r00 > r22:
        s = math.sqrt(1.0 + r00 - r11 - r22) * 2.0
        w = (r21 - r12) / s
        x = 0.25 * s
        y = (r01 + r10) / s
        z = (r02 + r20) / s
    elif r11 > r22:
        s = math.sqrt(1.0 + r11 - r00 - r22) * 2.0
        w = (r02 - r20) / s
        x = (r01 + r10) / s
        y = 0.25 * s
        z = (r12 + r21) / s
    else:
        s = math.sqrt(1.0 + r22 - r00 - r11) * 2.0
        w = (r10 - r01) / s
        x = (r02 + r20) / s
        y = (r12 + r21) / s
        z = 0.25 * s
    q = torch.tensor([w, x, y, z], dtype=torch.float32)
    return q / torch.clamp_min(torch.linalg.norm(q), 1e-12)


def build_octahedral_perm_quaternions(
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return all 24 chiral octahedral compensation quaternions [6, 4, 4] and perm code LUT [27].

    For a descending sort permutation pi = (p0, p1, p2) mapping s -> s' = (s_{p0}, s_{p1}, s_{p2}),
    each of the 4 matrices M_v = P_pi^T diag(sgn_0, sgn_1, sgn_2) with det(M_v) = +1 yields a unit
    quaternion q_comp such that right-multiplying q' = q * q_comp preserves Sigma = R S^2 R^T
    identically while mapping the sorted axes into canonical order s1 >= s2 >= s3.
    """
    perm_quats = torch.zeros((6, 4, 4), dtype=torch.float32)
    code_to_id = torch.full((27,), -1, dtype=torch.long)
    for pi_idx, (p0, p1, p2) in enumerate(PERM_ORDER):
        code_to_id[p0 * 9 + p1 * 3 + p2] = pi_idx
        m_base = torch.zeros((3, 3), dtype=torch.float32)
        m_base[p0, 0] = 1.0
        m_base[p1, 1] = 1.0
        m_base[p2, 2] = 1.0
        v_idx = 0
        for s0 in (1.0, -1.0):
            for s1 in (1.0, -1.0):
                for s2 in (1.0, -1.0):
                    mat = m_base * torch.tensor([s0, s1, s2], dtype=torch.float32)[None, :]
                    if float(torch.linalg.det(mat).item()) > 0.5:
                        perm_quats[pi_idx, v_idx] = _rotmat_to_quat_single(mat)
                        v_idx += 1
        if v_idx != 4:
            raise RuntimeError(f"Expected 4 proper rotations for perm {(p0, p1, p2)}, got {v_idx}.")
    if device is not None:
        perm_quats = perm_quats.to(device=device, dtype=dtype)
        code_to_id = code_to_id.to(device=device)
    else:
        perm_quats = perm_quats.to(dtype=dtype)
    return perm_quats, code_to_id


@torch.no_grad()
def compute_canonical_scale_and_rotation_targets(
    raw_log_scales: torch.Tensor,
    ref_quaternions: torch.Tensor,
    rotation_mode: str = "canonical_qw_max",
) -> Dict[str, Any]:
    """Compute canonical (l1, d12, d23) and constant per-Gaussian compensation quaternions.

    Args:
        raw_log_scales: [N, 3] unordered physical log-scales.
        ref_quaternions: [N, 4] unit reference quaternions (w, x, y, z) under reference view.
        rotation_mode:
            - 'canonical_qw_max': collapses all 48 equivalents (6 perms x 4 sign flips x 2 +-q)
              so the reference rotated quaternion has q_w >= max(|q_x|, |q_y|, |q_z|) >= 0.5.
            - 'min_angle': selects among the 4 proper signed permutations the one closest in
              angle to ref_quaternions.

    Returns:
        Dict with keys 'canonical_scales' [N, 3], 'q_comp' [N, 4], 'perm_idx' [N, 3],
        'pct_permuted' (float), and 'pct_ref_qw_max' (float).
    """
    if rotation_mode not in SUPPORTED_ROTATION_CANON_MODES:
        raise ValueError(
            f"Unsupported rotation_mode {rotation_mode!r}; expected one of {SUPPORTED_ROTATION_CANON_MODES}."
        )
    if raw_log_scales.ndim != 2 or raw_log_scales.shape[1] != 3:
        raise ValueError(f"Expected raw_log_scales [N, 3], got {tuple(raw_log_scales.shape)}.")
    if ref_quaternions.ndim != 2 or ref_quaternions.shape != (raw_log_scales.shape[0], 4):
        raise ValueError(
            f"Expected ref_quaternions [{raw_log_scales.shape[0]}, 4], got {tuple(ref_quaternions.shape)}."
        )

    n_pts = raw_log_scales.shape[0]
    device = raw_log_scales.device
    if n_pts == 0:
        return {
            "canonical_scales": raw_log_scales.clone(),
            "q_comp": torch.empty((0, 4), device=device, dtype=torch.float32),
            "perm_idx": torch.empty((0, 3), device=device, dtype=torch.long),
            "pct_permuted": 0.0,
            "pct_ref_qw_max": 100.0,
        }

    u = raw_log_scales.to(dtype=torch.float32)
    q_ref = normalize_quaternions_safe(ref_quaternions.to(dtype=torch.float32))

    s_sorted, perm_idx = torch.sort(u, dim=-1, descending=True)
    l1 = s_sorted[:, 0:1]
    d12 = torch.clamp_min(s_sorted[:, 0:1] - s_sorted[:, 1:2], 0.0)
    d23 = torch.clamp_min(s_sorted[:, 1:2] - s_sorted[:, 2:3], 0.0)
    canonical_scales = torch.cat([l1, d12, d23], dim=-1)

    perm_quats, code_to_id = build_octahedral_perm_quaternions(device=device, dtype=torch.float32)
    perm_code = perm_idx[:, 0] * 9 + perm_idx[:, 1] * 3 + perm_idx[:, 2]
    pid = code_to_id[perm_code]
    cand_q_comp = perm_quats[pid]  # [N, 4, 4]
    cand_q_new = quat_mul(q_ref[:, None, :], cand_q_comp)  # [N, 4, 4]

    row_ar = torch.arange(n_pts, device=device)
    if rotation_mode == "canonical_qw_max":
        best_v = cand_q_new[:, :, 0].abs().argmax(dim=-1)
        q_comp = cand_q_comp[row_ar, best_v]
        q_chosen = cand_q_new[row_ar, best_v]
        sign = torch.where(q_chosen[:, 0:1] < 0.0, -1.0, 1.0)
        q_comp = q_comp * sign
        q_final_ref = q_chosen * sign
    else:
        dots = (cand_q_new * q_ref[:, None, :]).sum(dim=-1)
        best_v = dots.abs().argmax(dim=-1)
        q_comp = cand_q_comp[row_ar, best_v]
        best_dot = dots[row_ar, best_v]
        sign = torch.where(best_dot < 0.0, -1.0, 1.0)[:, None]
        q_comp = q_comp * sign
        q_final_ref = cand_q_new[row_ar, best_v] * sign

    is_identity_perm = (perm_idx[:, 0] == 0) & (perm_idx[:, 1] == 1) & (perm_idx[:, 2] == 2)
    pct_permuted = float((~is_identity_perm).to(torch.float32).mean().item() * 100.0)
    pct_ref_qw_max = float(
        (q_final_ref[:, 0] >= q_final_ref[:, 1:].abs().amax(dim=-1) - 1e-4)
        .to(torch.float32)
        .mean()
        .item()
        * 100.0
    )

    return {
        "canonical_scales": canonical_scales,
        "q_comp": q_comp,
        "perm_idx": perm_idx,
        "pct_permuted": pct_permuted,
        "pct_ref_qw_max": pct_ref_qw_max,
    }


def _extract_camera_centers(
    train_cameras: Sequence[Any],
    device: torch.device,
) -> torch.Tensor:
    centers = []
    for cam in train_cameras:
        cc = getattr(cam, "camera_center", None)
        if cc is None:
            raise ValueError("Each training camera must expose camera_center.")
        centers.append(cc.detach().to(device=device, dtype=torch.float32).reshape(3))
    if not centers:
        raise ValueError("train_cameras must be non-empty for canonicalization distillation.")
    return torch.stack(centers, dim=0)


def _reset_optimizer_state_for_groups(
    optimizer: Optional[torch.optim.Optimizer],
    group_names: Sequence[str],
) -> int:
    """Clear Adam moments for modified parameter groups so stale unordered momentum is dropped."""
    if optimizer is None:
        return 0
    target_names = set(group_names)
    cleared = 0
    for group in optimizer.param_groups:
        if str(group.get("name", "")) in target_names:
            for p in group["params"]:
                if p in optimizer.state:
                    optimizer.state.pop(p, None)
                    cleared += 1
    return cleared


def canonicalize_model_scales_and_rotations(
    model: "SmolGaussianModel",
    train_cameras: Sequence[Any],
    distill_steps: int = 800,
    batch_size: int = 131072,
    rotation_mode: str = "canonical_qw_max",
    min_log: float = -12.0,
    max_log: float = 5.0,
    max_log_aspect: float = 0.0,
    max_aniso_ratio: float = DEFAULT_CANONICAL_MAX_ANISO_RATIO,
    seed: int = 0,
) -> Dict[str, Any]:
    """One-shot exact Sigma-invariant scale+rotation canonicalization with pure-MLP distillation.

    Idempotent: if model.scale_param_mode is already 'canonical_ordered', returns without mutating.
    """
    if getattr(model, "scale_param_mode", "unordered_log") == "canonical_ordered":
        return {"applied": False, "reason": "already_canonical"}
    if distill_steps < 0:
        raise ValueError(f"distill_steps must be >= 0, got {distill_steps}.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

    t0 = time.perf_counter()
    device = model.device
    n_pts = int(model.num_gaussians)
    if n_pts == 0:
        model.scale_param_mode = "canonical_ordered"
        return {"applied": True, "num_gaussians": 0, "elapsed_sec": 0.0}

    cam_centers = _extract_camera_centers(train_cameras, device=device)
    mean_cam = cam_centers.mean(dim=0)

    # Snapshot frozen teacher state BEFORE modifying parameters.
    dec_old = copy.deepcopy(model.attribute_decoder).to(device=device).eval()
    for p in dec_old.parameters():
        p.requires_grad_(False)
    feat_old = model._feature.detach().clone()
    xyz = model._xyz.detach()

    with torch.no_grad():
        if model.pos_encoding_mode == "octree_code":
            oct_code = model.compute_octree_positional_code()
            if getattr(model, "octree_input_centered", False):
                oct_code = oct_code * 2.0 - 1.0
            oct_emb_old = dec_old.mlp_oct(oct_code).detach()
        else:
            oct_code = None
            oct_emb_old = torch.zeros(
                (n_pts, model.octree_embedding_dim),
                device=device,
                dtype=feat_old.dtype,
            )

        vd_ref, r_ref = compute_viewing_information(xyz, mean_cam)
        fstar_ref = build_augmented_feature(feat_old, vd_ref, r_ref, oct_emb_old)
        raw_q_ref = dec_old.mlp_rotation(fstar_ref)
        old_rot_out_norm = float(raw_q_ref.norm(dim=-1).mean().item())
        q_ref_old = normalize_quaternions_safe(raw_q_ref)

        # 1. Exact scale sorting + 48-fold rotation compensation targets.
        canon_info = compute_canonical_scale_and_rotation_targets(
            raw_log_scales=model._scaling_controller.data,
            ref_quaternions=q_ref_old,
            rotation_mode=rotation_mode,
        )
        canonical_scales = project_canonical_scale_raw(
            canon_info["canonical_scales"],
            min_log=min_log,
            max_log=max_log,
            max_log_aspect=max_log_aspect,
            max_aniso_ratio=max_aniso_ratio,
        )
        model._scaling_controller.data.copy_(canonical_scales.to(dtype=model._scaling_controller.dtype))
        model.scale_param_mode = "canonical_ordered"

        q_comp = canon_info["q_comp"]  # [N, 4]
        l1 = canonical_scales[:, 0:1]
        d12 = canonical_scales[:, 1:2]
        d23 = canonical_scales[:, 2:3]
        r2_norm = torch.cat(
            [
                torch.ones_like(l1),
                torch.exp(-2.0 * d12),
                torch.exp(-2.0 * (d12 + d23)),
            ],
            dim=-1,
        )
        size_w = torch.exp(l1[:, 0]).clamp(min=1e-3, max=0.5)
        size_w = size_w / torch.clamp_min(size_w.mean(), 1e-8)

        # 2. Rescale mlp_rotation final linear layer so ||raw_q|| ~ 1.0 (exact identity under
        #    normalize(), eliminating 1/||z|| gradient attenuation when raw_q drifted to ~200).
        if old_rot_out_norm > 1.5:
            rot_linears = [
                m for m in model.attribute_decoder.mlp_rotation.modules() if isinstance(m, nn.Linear)
            ]
            if rot_linears:
                last_lin = rot_linears[-1]
                last_lin.weight.data.div_(old_rot_out_norm)
                if last_lin.bias is not None:
                    last_lin.bias.data.div_(old_rot_out_norm)

    # 3. Fast pure-MLP covariance-weighted distillation across training camera centers.
    final_cov_loss = 0.0
    final_q_loss = 0.0
    final_color_loss = 0.0
    final_opacity_loss = 0.0

    if distill_steps > 0:
        was_training = model.attribute_decoder.training
        model.attribute_decoder.train()
        param_groups = [
            {"params": [model._feature], "lr": 0.03},
            {"params": list(model.attribute_decoder.mlp_rotation.parameters()), "lr": 0.006},
            {"params": list(model.attribute_decoder.mlp_color.parameters()), "lr": 0.003},
            {"params": list(model.attribute_decoder.mlp_opacity.parameters()), "lr": 0.002},
        ]
        if oct_code is not None:
            param_groups.append(
                {"params": list(model.attribute_decoder.mlp_oct.parameters()), "lr": 0.003}
            )
        distill_opt = torch.optim.Adam(param_groups)
        distill_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            distill_opt, T_max=int(distill_steps), eta_min=1e-4
        )
        gen = torch.Generator(device=device).manual_seed(int(seed) + 19037)
        num_cams = int(cam_centers.shape[0])
        eff_batch = min(n_pts, int(batch_size))

        for _ in range(int(distill_steps)):
            distill_opt.zero_grad(set_to_none=True)
            ci = int(torch.randint(0, num_cams, (1,), generator=gen, device=device).item())
            if eff_batch == n_pts:
                idx = None
                x_b = xyz
                f_old_b = feat_old
                oct_old_b = oct_emb_old
                q_comp_b = q_comp
                r2_b = r2_norm
                size_b = size_w
                f_new_b = model._feature
                oct_code_b = oct_code
            else:
                idx = torch.randint(0, n_pts, (eff_batch,), generator=gen, device=device)
                x_b = xyz[idx]
                f_old_b = feat_old[idx]
                oct_old_b = oct_emb_old[idx]
                q_comp_b = q_comp[idx]
                r2_b = r2_norm[idx]
                size_b = size_w[idx]
                f_new_b = model._feature[idx]
                oct_code_b = oct_code[idx] if oct_code is not None else None

            vd_b, r_b = compute_viewing_information(x_b, cam_centers[ci])
            with torch.no_grad():
                fs_old = build_augmented_feature(f_old_b, vd_b, r_b, oct_old_b)
                q_old_b = normalize_quaternions_safe(dec_old.mlp_rotation(fs_old))
                q_tgt_b = quat_mul(q_old_b, q_comp_b)
                rot_tgt = quaternion_to_rotation_matrix(q_tgt_b)
                cov_tgt = (rot_tgt * r2_b[:, None, :]) @ rot_tgt.transpose(-1, -2)
                c_tgt_b = dec_old.mlp_color(fs_old)
                o_tgt_b = torch.abs(dec_old.mlp_opacity(fs_old))
                w_vis = (o_tgt_b[:, 0] + 0.05) * (0.5 + 0.5 * size_b)

            oct_new_b = (
                model.attribute_decoder.mlp_oct(oct_code_b)
                if oct_code_b is not None
                else oct_old_b
            )
            fs_new = build_augmented_feature(f_new_b, vd_b, r_b, oct_new_b)
            q_pred = normalize_quaternions_safe(model.attribute_decoder.mlp_rotation(fs_new))
            rot_pred = quaternion_to_rotation_matrix(q_pred)
            cov_pred = (rot_pred * r2_b[:, None, :]) @ rot_pred.transpose(-1, -2)
            c_pred = model.attribute_decoder.mlp_color(fs_new)
            o_pred = torch.abs(model.attribute_decoder.mlp_opacity(fs_new))

            loss_cov = (((cov_pred - cov_tgt) ** 2).mean(dim=(-1, -2)) * w_vis).mean()
            if rotation_mode == "canonical_qw_max":
                loss_q = F.mse_loss(q_pred, q_tgt_b)
            else:
                loss_q = (1.0 - (q_pred * q_tgt_b).sum(dim=-1).abs()).mean()
            loss_c = (((c_pred - c_tgt_b) ** 2).mean(dim=-1) * w_vis).mean()
            loss_o = F.mse_loss(o_pred, o_tgt_b)
            loss = 10.0 * loss_cov + 0.2 * loss_q + 10.0 * loss_c + 3.0 * loss_o
            loss.backward()
            distill_opt.step()
            distill_sched.step()

            final_cov_loss = float(loss_cov.detach().item())
            final_q_loss = float(loss_q.detach().item())
            final_color_loss = float(loss_c.detach().item())
            final_opacity_loss = float(loss_o.detach().item())

        if not was_training:
            model.attribute_decoder.eval()

    # 4. Measure post-distillation canonical hemisphere alignment & clear stale Adam moments.
    with torch.no_grad():
        oct_final = (
            model.attribute_decoder.mlp_oct(oct_code)
            if oct_code is not None
            else oct_emb_old
        )
        fs_ref_new = build_augmented_feature(model._feature, vd_ref, r_ref, oct_final)
        q_ref_new = normalize_quaternions_safe(model.attribute_decoder.mlp_rotation(fs_ref_new))
        pct_post_qw_max = float(
            (q_ref_new[:, 0] >= q_ref_new[:, 1:].abs().amax(dim=-1) - 1e-3)
            .to(torch.float32)
            .mean()
            .item()
            * 100.0
        )

    cleared_states = _reset_optimizer_state_for_groups(
        model.optimizer,
        group_names=(
            "scaling_controller",
            "feature",
            "mlp_rotation",
            "mlp_color",
            "mlp_opacity",
            "mlp_oct",
        ),
    )
    if model.optimizer is not None:
        model.optimizer.zero_grad(set_to_none=True)

    elapsed = float(time.perf_counter() - t0)
    return {
        "applied": True,
        "num_gaussians": n_pts,
        "rotation_mode": rotation_mode,
        "distill_steps": int(distill_steps),
        "elapsed_sec": elapsed,
        "pct_permuted": float(canon_info["pct_permuted"]),
        "old_rot_out_norm": old_rot_out_norm,
        "pct_post_qw_max": pct_post_qw_max,
        "final_cov_loss": final_cov_loss,
        "final_q_loss": final_q_loss,
        "final_color_loss": final_color_loss,
        "final_opacity_loss": final_opacity_loss,
        "cleared_optimizer_states": int(cleared_states),
    }
