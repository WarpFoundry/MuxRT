"""Dispatch independent single-sample requests on real fixed-width Intel NPU graphs."""
import argparse
import json
import tempfile
from pathlib import Path

from tests.harness.npu_batch import trial


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "pair", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result = trial(args.fixture, args.pair, Path(tmp))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
