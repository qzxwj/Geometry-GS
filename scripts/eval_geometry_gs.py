"""Release evaluation CLI for Geometry-GS (exact in-memory bitstream + float16 evaluator).

Thin, bit-identical release alias delegating directly to `scripts/eval_smol_nozip.py`
so both Geometry-GS checkpoints and Smol-GS baseline checkpoints share the exact same
codec, quantization, dual-protocol LPIPS, and CUDA-synchronized FPS measurement code.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_smol_nozip import evaluate_ckpt_nozip, main  # noqa: E402,F401

__all__ = ["evaluate_ckpt_nozip", "main"]


if __name__ == "__main__":
    main()
