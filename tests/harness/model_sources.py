"""Locate the optional source checkout for white-box model regression tests."""

import os
from pathlib import Path
import sys


def load_qwen_sources():
    checkout = os.environ.get("MUXRT_TEST_MODEL_PACKAGES")
    if not checkout:
        raise RuntimeError(
            "Set MUXRT_TEST_MODEL_PACKAGES to the model package source checkout"
        )
    root = Path(checkout).resolve()
    sys.path[:0] = [
        str(root / "qwen"),
        str(Path(__file__).resolve().parents[2] / "src/platform/python"),
        str(Path(__file__).resolve().parents[2]),
    ]
    return root
