"""Replay an upstream MNIST sample and a concurrent CUDA generation through the product entry points."""
import argparse
import json
from pathlib import Path

from tests.harness.intel_npu import trial


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog",type=Path)
    parser.add_argument("mnist",type=Path)
    args=parser.parse_args()
    print(json.dumps(trial(args.catalog,args.mnist),indent=2))
