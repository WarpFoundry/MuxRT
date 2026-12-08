"""Publish prepared model packages into an HTTP-servable directory."""

import argparse
from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[4]

sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
from release_index import publish_index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("packages", type=Path, nargs="+")
    args = parser.parse_args()
    publish_index(args.packages, args.directory)
