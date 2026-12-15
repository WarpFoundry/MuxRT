"""Replay compiled RMS widths with fused FP4 packing in a private worker."""
from argparse import ArgumentParser
from pathlib import Path

from answer_likelihood import PROBE
from readout_margin import MARK, build
from rms_trees import replace, variant


def packed(source, following):
    return variant(source, 16, following, True, packed=True)


def instrument(src, folder, following, scores):
    if scores:
        header = folder/"extensions/dense-cuda/decoder.cuh"
        header.write_text(replace(header.read_text(), MARK, PROBE+MARK))
    return packed(src, following)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("following", type=int, choices=(8, 16))
    parser.add_argument("--scores", action="store_true")
    args = parser.parse_args()
    args.folder.mkdir()
    build(args.folder, args.binary, name="full_window.cuh",
          transform=lambda src: instrument(src, args.folder, args.following, args.scores))
