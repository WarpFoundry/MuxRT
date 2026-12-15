"""Validate replay order and compare completed sessions and resident requests."""
import gzip
import json
from pathlib import Path
from statistics import median, mean
import sys

from compare import PANEL


def read(path, samples):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
        result = json.load(f)
    rows = result["rows"]
    expected = [(key, -1, 64) for key in samples]
    for rep in range(3):
        for i, key in enumerate(samples):
            for n in ((1, 64) if (rep+i) % 2 == 0 else (64, 1)):
                expected.append((key, rep, n))
    if [(r["id"], r["repeat"], len(r["tokens"])) for r in rows] != expected:
        raise ValueError(f"invalid panel or order in {path}")
    one, full = ([r["seconds"] for r in rows if r["repeat"] >= 0 and len(r["tokens"]) == n]
                 for n in (1, 64))
    cold = result["session"]
    metrics = (cold, cold - sum(r["seconds"] for r in rows[1:16]),
               median(one)*1000, median(full)*1000, 64/mean(full), 63/(mean(full)-mean(one)))
    return result, metrics


def main(paths):
    with gzip.open(PANEL, "rt") as f:
        samples = {r["id"]: r["input_ids"][0] for r in map(json.loads, f) if r["repeat"] == 0}
    if len(samples) != 16:
        raise ValueError("expected 16 distinct prompts")
    groups = {}
    prompts = None
    native = None
    runs = [(path, *read(path, samples)) for path in paths]
    runs.sort(key=lambda run: run[1]["engine"] != "native")
    print("run session_s first_response_s one_ms full_ms tok/s estimated_decode_tok/s")
    for path, result, metrics in runs:
        panel = result.get("prompts", samples)
        if list(panel) != list(samples) or (prompts is not None and prompts != panel):
            raise ValueError(f"prompt mismatch in {path}")
        prompts = panel
        key = result["model"], result["engine"], result["version"]
        groups.setdefault(key, []).append(metrics)
        print(path.name, *(round(x, 3) for x in metrics))
        tokens = [row["tokens"] for row in result["rows"]]
        if result["engine"] == "native":
            if native is None:
                native = tokens
            if native != tokens:
                raise ValueError(f"native output changed in {path}")
        elif native is not None:
            print("exact matches out of 112:", sum(a == b for a, b in zip(native, tokens)))
            for name, a, b in zip(samples, native, tokens):
                if a != b:
                    i = next(i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1])
                    print(name, "first difference", i, a[i], b[i])
    if len({k[0] for k in groups}) != 1:
        raise ValueError("model mismatch")
    for key, rows in groups.items():
        print(*key, "median", *(round(median(col), 3) for col in zip(*rows)))


if __name__ == "__main__":
    main(sorted(map(Path, sys.argv[1:])))
