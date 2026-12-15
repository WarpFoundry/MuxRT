"""Test ten productive warps with the original sixteen-way final reduction."""
from argparse import ArgumentParser
from pathlib import Path

from readout_margin import build
from rms_trees import replace


def compact(source):
    source = replace(source, "total=sums[lane%16];", "total=lane%16<10 ? sums[lane%16] : 0.f;")
    if source.count("<<<n,512>>>") != 5:
        raise ValueError("unexpected grouped normalization launch sites")
    return source.replace("<<<n,512>>>", "<<<n,320>>>")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir()
    build(args.folder, args.binary, name="full_window.cuh", transform=compact)
