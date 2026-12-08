"""Replay four real models through one local service and one CUDA device."""
import argparse
import json
from pathlib import Path

from tests.harness.four_gpu_tasks import replay


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "wav", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(replay(args.catalog, args.wav), ensure_ascii=False, indent=2)+"\n")
