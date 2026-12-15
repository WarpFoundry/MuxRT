"""Recompute each first divergent greedy token on the shared prefix."""
import gzip
import json
from pathlib import Path
import subprocess
import sys

from compare import PANEL
from report import read


def main(reference, model, descriptor, native, external):
    with gzip.open(PANEL, "rt") as f:
        prompts = {r["id"]: r["input_ids"][0] for r in map(json.loads, f) if r["repeat"] == 0}
    left, right = (read(Path(path), prompts)[0]["rows"] for path in (native, external))
    for key, a, b in zip(prompts, left, right):
        x, y = a["tokens"], b["tokens"]
        if x == y:
            continue
        index = next(i for i, pair in enumerate(zip(x, y)) if pair[0] != pair[1])
        job = dict(input_ids=prompts[key]+x[:index], max_new_tokens=1)
        token, = json.loads(subprocess.check_output([reference, model, descriptor, json.dumps(job)]))
        print(json.dumps(dict(id=key, index=index, native=x[index], external=y[index], fp64=token)),
              flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
