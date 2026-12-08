"""Replay selective warmup and loss of a live GPU worker while another model holds audio."""
import argparse
import json
from pathlib import Path

from tests.harness.gpu_instance_isolation import replay


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["catalog","wav","report"]:
        p.add_argument(key,type=Path)
    args = p.parse_args()
    args.report.write_text(json.dumps(replay(args.catalog,args.wav),ensure_ascii=False,indent=2)+"\n")
