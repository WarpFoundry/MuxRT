"""Run two fixed graphs of one MNIST revision on the same Intel NPU."""
import argparse
import json
from pathlib import Path

from tests.harness.npu_profiles import trial


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mnist", type=Path)
    cli.add_argument("pair_blob", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(
        json.dumps(trial(args.mnist, args.pair_blob), indent=2) + "\n"
    )
