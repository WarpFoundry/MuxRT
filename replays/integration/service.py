"""Verify preemption/resumption and concurrent CPU/GPU requests on two installed models."""
import argparse
import json
from pathlib import Path

from tests.harness.service import trial


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("catalog", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.write_text(json.dumps(trial(args.catalog), indent=2) + "\n")
