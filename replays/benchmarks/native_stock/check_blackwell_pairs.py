"""Recheck both rc35 timing panels and exact answers against the FlashInfer controls."""
import argparse
import json
from pathlib import Path

from check_length_pairs import check as lengths
from check_recipe_pairs import ANCHORS, check as recipes

WORKER = "82e453437d29abb5e0b2fb64dbfb7d24913fc1813235a94d791bdfb3446ce870"


def check(root, mode, model, choices):
    candidate = (root, "MuxRT 0.2.0-rc35", WORKER)
    return dict(chat=recipes(ANCHORS.parent/"recipe-pairs", mode, model, choices,
                             flashinfer=True, candidate=candidate),
                lengths=lengths(ANCHORS.parent/"length-pairs", mode, candidate=candidate))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "bf16", "nvfp4", "choices"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--require-gains", action="store_true")
    args = parser.parse_args()
    result = {mode: check(args.root, mode, getattr(args, mode), args.choices)
              for mode in ("bf16", "nvfp4")}
    print(json.dumps(result, indent=2))
    for mode in result.values():
        if (mode["lengths"]["native"]["first_difference"]
                or any(mode["chat"][k]["changed"] for k in ("choices", "sequence"))):
            raise SystemExit("outputs differ")
        if args.require_gains and any(case["change_pct"][phase] <= 0
                                      for case in mode.values() for phase in ("prefill", "decode")):
            raise SystemExit("both phases must improve in every workload")
