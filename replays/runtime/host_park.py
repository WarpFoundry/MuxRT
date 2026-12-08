"""Interrupt two live sessions on one GPU worker, run a foreground model and reload their state."""
import argparse
import json
from pathlib import Path

from tests.harness.host_park import trial


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalog",type=Path)
    p.add_argument("result",type=Path)
    p.add_argument("--mode",choices=["enabled","disabled","cancel"],default="enabled")
    args=p.parse_args()
    args.result.write_text(json.dumps(trial(args.catalog,args.mode!="disabled",args.mode=="cancel"),indent=2)+"\n")
