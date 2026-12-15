"""Intervene on individual GEMM reductions with identical prompts and budgets."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from chunk_invariance import run, tasks

MASKS = (0, 1, 2, 4, 8, 10, 15)


def observe(binary, model):
    # The earlier budget comparison found exactly one changed answer.
    selected = [t for t in tasks(model) if t["id"] == "lookup/10"]
    policy = {}
    for mask in MASKS:
        with TemporaryDirectory() as folder:
            env = dict(os.environ, MUXRT_BF16_REDUCTIONS=str(mask))
            policy[str(mask)] = run(binary, model, Path(folder), selection=selected, env=env)
            print(mask, [r["tokens"] for r in policy[str(mask)]["trials"][:3]], flush=True)
    return policy


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("binary", "model", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(observe(args.binary, args.model))+"\n")
