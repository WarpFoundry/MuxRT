"""Replay admission, rollback and commit between two GPU workers on the same device."""
import argparse
import json
from pathlib import Path

from tests.harness.service_relocation import trial


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    args.report.write_text(json.dumps(trial(args.catalog), indent=2) + "\n")
