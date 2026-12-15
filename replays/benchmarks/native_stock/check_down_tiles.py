"""Validate one-tile down projections against the uncapped reduction and vLLM."""
from argparse import ArgumentParser
from pathlib import Path

from check_down_reduction import ROOT, TRIAL, compare, read, receipt, validate
from check_deployed_reduction import PLUGINS

TILED = ROOT/"fixed"
WORKER = "5663d9059bf734b066d9a35bc3f7fc14e318f8b53a6e54fb1aee4b38ffc47e33"


def check(model):
    previous = receipt("trial", TRIAL)
    for name in ("budget", "nvfp4-timing-final", "nvfp4-quality-final", "holdout/nvfp4-quality-final"):
        run = read(TILED, name)
        if (run["worker"] != WORKER or run["plugin"] != PLUGINS["nvfp4"]
                or run["bf16_reduction"] is not None
                or any(previous[k] != run[k] for k in ("files", "gpu"))):
            raise ValueError("different tile configuration")
    trial, changed = validate(model, previous)
    tiled, drift = validate(model, read(TILED, "budget"))
    print("uncapped and tiled changes across budgets", len(changed), len(drift))
    for limit in (0, 128, 320):
        diff = [key for key in trial if trial[key][limit] != tiled[key][limit]]
        print("changed at", limit, len(diff))
        if limit == 128 and diff:
            raise ValueError("single-tile calls changed")
    return compare(model, TILED, WORKER, drift)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    if check(args.model):
        raise SystemExit("tiled trial failed budget, stream or quality parity")
