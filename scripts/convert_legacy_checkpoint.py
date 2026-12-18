"""Convert a stage checkpoint written before the repository renaming to the current format names.

Stage checkpoints are plain dicts of tensors and strings (no pickled classes), so only the
embedded format identifiers and the entropy context mode string need to be rewritten.
Tensors, optimizer state, RNG state, and every numeric value are copied unchanged.

Old command lines / cfg_args need the same renaming by hand: drop the former `smol_` prefix from
every flag (`--smol_lambda_q` -> `--lambda_q`, `--no_smol_use_mlp_scaling` -> `--no_use_mlp_scaling`)
and replace the context mode value `hier_qkv_geom` with `hier_geom`.

Usage:
    python scripts/convert_legacy_checkpoint.py --in old/stage_ckpt_step20000.pth \
        --out new/stage_ckpt_step20000.pth
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Dict, Tuple

import torch

LEGACY_STRING_MAP: Dict[str, str] = {
    "smol_gs_stage_checkpoint": "geometry_gs_stage_checkpoint",
    "smol_gs_abstract_gaussian": "geometry_gs_abstract_gaussian",
    "smol_gs_v3_step3": "geometry_gs_attribute_decoder",
    "smol_aabb_v1": "aabb",
    "smol_coordinate_compression_hooks": "coordinate_compression_hooks",
    "smol_feature_compression_hooks": "feature_compression_hooks",
    "smol_entropy_context_weights": "entropy_context_weights",
    "hier_qkv_geom": "hier_geom",
}


def convert_payload(obj: Any) -> Tuple[Any, int]:
    """Recursively rewrite legacy string values; returns (converted_obj, num_replacements)."""
    if isinstance(obj, str):
        new = LEGACY_STRING_MAP.get(obj, obj)
        return new, int(new != obj)
    if isinstance(obj, dict):
        total = 0
        out = obj.__class__()
        for key, value in obj.items():
            new_value, n = convert_payload(value)
            out[key] = new_value
            total += n
        return out, total
    if isinstance(obj, list):
        items = [convert_payload(v) for v in obj]
        return [v for v, _ in items], sum(n for _, n in items)
    if isinstance(obj, tuple):
        items = [convert_payload(v) for v in obj]
        return tuple(v for v, _ in items), sum(n for _, n in items)
    return obj, 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--in", dest="in_path", required=True, help="Legacy stage checkpoint (.pth).")
    parser.add_argument("--out", dest="out_path", required=True, help="Converted checkpoint path.")
    args = parser.parse_args()

    if os.path.abspath(args.in_path) == os.path.abspath(args.out_path):
        raise ValueError("--out must differ from --in; the legacy checkpoint is never overwritten.")
    payload = torch.load(args.in_path, map_location="cpu")
    converted, n = convert_payload(payload)
    out_dir = os.path.dirname(os.path.abspath(args.out_path))
    os.makedirs(out_dir, exist_ok=True)
    torch.save(converted, args.out_path)
    print(f"Rewrote {n} legacy identifier(s): {args.in_path} -> {args.out_path}")


if __name__ == "__main__":
    main()
