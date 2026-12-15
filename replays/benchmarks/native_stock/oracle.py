"""Recompute each first divergent greedy token on the shared prefix."""
import gzip
import json
from pathlib import Path
import subprocess
import sys

from compare import PANEL
from report import read


def main(reference, model, descriptor, native, external, *, earliest=False):
    with gzip.open(PANEL, "rt") as f:
        prompts = {r["id"]: r["input_ids"][0] for r in map(json.loads, f) if r["repeat"] == 0}
    a_run, b_run = (read(Path(path), prompts)[0] for path in (native, external))
    if (a_run["model"] != b_run["model"] or
            a_run.get("prompts", prompts) != b_run.get("prompts", prompts)):
        raise ValueError("expected matching checkpoints and prompt IDs")
    prompts = a_run.get("prompts", prompts)
    left, right = a_run["rows"], b_run["rows"]
    differences = []
    for key, a, b in zip(prompts, left, right):
        x, y = a["tokens"], b["tokens"]
        if x == y:
            continue
        index = next(i for i, pair in enumerate(zip(x, y)) if pair[0] != pair[1])
        differences.append((index, key, x, y))
    if earliest:
        differences = sorted(differences)[:1]
    for index, key, x, y in differences:
        job = dict(input_ids=prompts[key]+x[:index], max_new_tokens=1)
        token, = json.loads(subprocess.check_output([reference, model, descriptor, json.dumps(job)]))
        print(json.dumps(dict(id=key, index=index, native=x[index], external=y[index], fp64=token)),
              flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    earliest = args[:1] == ["--earliest"]
    main(*(args[1:] if earliest else args), earliest=earliest)
