"""Keep single-row split attention inside a shared prompt projection."""
from argparse import ArgumentParser
from pathlib import Path

from readout_margin import build
from rms_trees import replace


def attention(src):
    # The production plan limits this reduction to NVFP4.
    return replace(src, "const bool mixed=fused && span && boundary",
                   "const bool mixed=span && boundary")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir()
    build(args.folder, args.binary, name="full_window.cuh", transform=attention)
