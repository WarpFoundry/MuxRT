"""Check native NVFP4 projection error, scheduling stability and item retention."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from tokenizers import Tokenizer

from check_live_projection import PROBE
from check_span_store import BINARY, DATA, SPAN, audit, schedule
from check_staggered import read
from check_rms_trees import controls, quality_rows, score
from chunk_invariance import tasks, validate

ROOT = DATA/"sum"
TRIAL = "be6d70633cfbaa5d7ac0e6766bb8ff1e07d96d6eeb0504c51f567d56a12bf8e2"
LIBRARY = "6206e489dcc0746b7a1bfa1f16bbc8fd64b9300c0cdeaeeeb088b5400df700ae"


def receipt(name, worker, mode="nvfp4"):
    run = read(ROOT, name)
    ref = read(SPAN, mode+"-timing-final")
    if run["worker"] != worker or any(run[k] != ref[k] for k in ("gpu", "files")):
        raise ValueError("different device, checkpoint or worker")
    return run


def projections(model, base, trial):
    run = receipt("observer", PROBE)
    if run["library"] != LIBRARY:
        raise ValueError("different comparison library")
    selected = [t for t in tasks(model) if len(t["tokens"]) == 751]
    expected = [(task, patch) for task in selected for patch in ([], [3])]
    counts = Counter()
    for row, (task, patch) in zip(run["trials"], expected, strict=True):
        endpoint = trial if patch else base
        key = task["id"]
        if (row["item"] != key or row["prompt"] != sha256(json.dumps(task["tokens"]).encode()).hexdigest()
                or row["patch"] != patch or row["tokens"] != endpoint[key][0]
                or len(row["edits"]) != 144 or row["tactics"]):
            raise ValueError(f"projection intervention did not reproduce {key}")
        for site, edits in enumerate(row["edits"]):
            if edits and (site % 4 != 3 or site == 143):
                raise ValueError("unexpected projection change")
            last = -1
            for i, a, b, ref in edits:
                if not last < i < 751*2560 or a == b or any(not 0 <= t <= 65535 for t in (a, b, ref)):
                    raise ValueError("invalid sparse projection mismatch")
                last = i
                if not patch:
                    counts["native" if a == ref else "trial" if b == ref else "neither"] += 1
    print("unchanged input trajectory", counts)
    if counts != {"trial": 1037, "native": 521, "neither": 9}:
        raise ValueError("unexpected comparison against decoded dot products")


def check(model):
    base, changed = validate(model, receipt("base", BINARY))
    if changed:
        raise ValueError("production response changed with prefill budget")
    trial, changed = validate(model, receipt("trial", TRIAL))
    print("changed with budget", len(changed), changed)
    print("changed first tokens", sum(len({t[0] for t in group.values()}) > 1 for group in trial.values()))
    projections(model, base, trial)
    return compare(model, ROOT, TRIAL, changed)


def compare(model, folder, worker, changed):
    panel = schedule(model, False)
    _, reference = audit("nvfp4", "vllm-0", panel)
    metrics, streams = audit("nvfp4", "timing-final", panel, candidate=folder, worker=worker, bf16_cap=256)
    print("diagnostic only", metrics)
    first = [[next((i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), None)
              for a, b in zip(pair, ref, strict=True)] for pair, ref in zip(streams, reference, strict=True)]
    print("timing differences", first)
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    failed = bool(changed) or streams != reference
    for independent in (False, True):
        panel = schedule(model, True, holdout=independent)
        items = quality_rows(model, holdout=independent)

        def correct(pairs):
            grades = score(tokenizer, *items, pairs)[0]
            return {(j, i) for j, group in enumerate(grades) for i, passed in enumerate(group) if passed}

        def answers(path, digest):
            folder = path/"holdout" if independent else path
            _, pairs = audit("nvfp4", "quality-final", panel, candidate=folder, worker=digest, bf16_cap=256)
            return correct(pairs)

        def ids(keys):
            return [items[j][i]["id"] for j, i in sorted(keys)]

        previous = answers(SPAN, BINARY)
        current = answers(folder, worker)
        required = set().union(*(correct(pairs) for _, _, pairs in controls(panel, independent)))
        print("holdout" if independent else "original", "gained", ids(current-previous),
              "lost", ids(previous-current), "missed", ids(required-current))
        failed |= bool((required | previous)-current)
    return failed


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--bf16", type=Path, required=True)
    parser.add_argument("--require-parity", action="store_true")
    args = parser.parse_args()
    _, changed = validate(args.bf16, receipt("bf16", BINARY, "bf16"))
    print("BF16 changed with budget", len(changed), changed)
    if changed != ["lookup/10"]:
        raise ValueError("unexpected BF16 budget comparison")
    if check(args.model) and args.require_parity:
        raise SystemExit("trial failed scheduling, stream or quality parity")
