"""Measure separate mixed rows with the cached dual decode experiment."""
from argparse import ArgumentParser
from pathlib import Path

from peer_fast import fast
from readout_margin import build
from rms_trees import replace


def separate(folder, src):
    decoder = folder/"extensions/dense-cuda/decoder.cuh"
    decoder.write_text(replace(decoder.read_text(), "if (timed_mixed ||",
                               "if ((s.full_window() && std::min(a,b)==1 && a!=b) || timed_mixed ||"))
    return fast(src, True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir()
    build(args.folder, args.binary, name="full_window.cuh", transform=lambda src: separate(args.folder, src))
