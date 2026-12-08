"""Replay ordered microphone chunks and another task on the same deployed GPU."""
import argparse
import json
from pathlib import Path

from tests.harness.audio_input import replay


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "wav", "report"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.report.write_text(json.dumps(replay(args.catalog, args.wav), indent=2) + "\n")
