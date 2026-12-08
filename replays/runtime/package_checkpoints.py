"""Exercise legacy elastic checkpoint parking and relocation through the GPU service and SDK."""
import argparse
import json
from pathlib import Path

from tests.harness.package_checkpoints import replay


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("python", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(replay(str(args.python.resolve())), indent=2) + "\n"
    )
