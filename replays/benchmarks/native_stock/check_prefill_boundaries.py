"""Audit prefill token assignments and compare identical input schedules."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path

from check_rms_trees import DATA, CACHE, controls, native, inputs, first, different
from check_staggered import audit, read, schedule

ROOT = DATA/"shape"
WORKERS = {128: "6e3164145090f8c5eaf11a0a1675286473f680f389fe6373683d13a896b041b1",
           320: "2a37eadf8164160f3d91fc3f4e594cd18fe26bba01ae74ab629f8ceb8bbe449c"}


def chunks(length, budget):
    full, tail = divmod(length, budget)
    return [budget]*full+([tail] if tail else [])


def check_steps(run, panel, cap):
    changed = []
    for i, (pair, steps, solo, rows) in enumerate(zip(panel, run["steps"], run["solo"],
                                                     run["trials"], strict=True)):
        (a, n), (b, m) = pair
        if solo["steps"] != [[x] for x in chunks(len(b), cap)]:
            raise ValueError("invalid standalone prefill")
        join = next(j for j, step in enumerate(steps) if len(step) == 2)
        prefill = [[1, x] for x in chunks(len(b), cap-1)]
        shared = n-join-len(prefill)
        if not 0 < join < n or not 0 <= shared < m:
            raise ValueError("invalid overlap")
        expected = [[len(a)]]+[[1]]*(join-1)+prefill+[[1, 1]]*shared+[[1]]*(m-1-shared)
        if steps != expected:
            raise ValueError(f"unexpected scheduler steps for pair {i}")
        if solo["token"] != rows[1]["tokens"][0]:
            changed.append(i)
    return changed


def check_span():
    run = json.loads((ROOT/"span.json").read_text())
    if run["gpu"] != "NVIDIA GeForce RTX 5060 Ti" or run["vllm"] != "0.35.0":
        raise ValueError("different span reference")
    expected = [(n, cap, peer, balanced) for n in (463, 607, 751, 796, 895)
                for cap in (128, 320) for peer, balanced in ((0, False), (1, False), (1, True))]
    total = 0
    for row, (n, cap, peer, balanced) in zip(run["cases"], expected, strict=True):
        sizes = chunks(n, cap-peer)
        if balanced:
            turns = (n+cap-1)//cap
            base, extra = divmod(n, turns)
            sizes = [base+int(i < extra) for i in range(turns)]
        if row != dict(length=n, cap=cap, peer=peer, balanced=balanced, sizes=sizes,
                       native=0, fa2=0, between=0):
            raise ValueError("invalid or divergent span comparison")
        total += n*4096
    print(total, "matching BF16 attention elements")


def check(model, cap, independent):
    folder = ROOT/str(cap)/("holdout" if independent else "quality")
    panel = inputs(model) if independent else schedule(model, True)
    name = "quality-vllm" if cap == 128 else "quality-vllm-320"
    run = read(folder, "nvfp4-"+name)
    raw = gzip.decompress((folder/f"nvfp4-{name}.json.gz").read_bytes())
    expected = json.loads((CACHE/f"fresh-{cap}.json").read_text())
    expected["run_sha256"] = sha256(raw).hexdigest()
    if json.loads((folder/"profile.json").read_text()) != expected:
        raise ValueError("vLLM compiled artifact changed")
    _, replay = audit("nvfp4", name, panel, controls=folder)
    prior, = [pairs for label, _, pairs in controls(panel, independent) if label == f"fresh-{cap}"]
    if first(prior) != first(replay):
        raise ValueError("dispatch logging changed first tokens")
    changed = check_steps(run, panel, cap)
    _, filled = audit("nvfp4", "quality-final", panel, candidate=folder, request_cap=cap,
                      worker=WORKERS[cap], fill=True)
    balanced = native(panel, independent, "fma-16-8" if cap == 128 else "fma-16-16")
    if first(balanced) != first(filled):
        raise ValueError("resplitting MuxRT changed first tokens")
    print(cap, folder.name, "vLLM solo changes", changed,
          "MuxRT resplit changes", different(first(balanced), first(filled)),
          "cross-engine differences", different(first(replay), first(filled)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    check_span()
    for budget in WORKERS:
        for holdout in (False, True):
            check(args.model, budget, holdout)
