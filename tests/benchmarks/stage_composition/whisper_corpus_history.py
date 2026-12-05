"""Compare complete Whisper corpus starts with previously archived outputs and fixed grants."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path


def load(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as stream:
        return json.load(stream)


def starts(item):
    if isinstance(item, list):
        for entry in item:
            if isinstance(entry, (dict, list)):
                yield from starts(entry)
    elif isinstance(item, dict):
        if "grant" in item and "median_ms" in item and item.get("rows"):
            if isinstance(item["rows"], list) and "output_sha256" in item["rows"][0]:
                yield item
        else:
            for entry in item.values():
                if isinstance(entry, (dict, list)):
                    yield from starts(entry)


def signature(run):
    return [(r["id"], r["output_sha256"], r["reason"], r["tokens"]) for r in run["rows"]]


def report(archive, current):
    corpus = load(current)
    release = corpus["groups"]["graph"][0]
    expected = signature(release)
    groups = corpus["groups"]
    for group in groups.values():
        for run in group:
            if signature(run) != expected or run["grant"] != release["grant"]:
                raise ValueError("current corpus outputs or grants differ")
    seen = set()
    best = None
    for path in sorted(archive.rglob("*")):
        if path.is_relative_to(current.parent) or not path.name.endswith((".json", ".json.gz")):
            continue
        for run in starts(load(path)):
            if run["grant"] != release["grant"] or signature(run) != expected:
                continue
            digest = hashlib.sha256(json.dumps(run["rows"], sort_keys=True).encode()).digest()
            if digest in seen:
                continue
            seen.add(digest)
            if best is None or run["median_ms"] < best["median_ms"]:
                best = dict(median_ms=run["median_ms"], source=str(path.relative_to(archive)), plan=run["plan"])
    if best is None:
        raise ValueError("no historical start with matching output and grant")
    medians = {arm: [r["median_ms"] for r in group] for arm, group in groups.items()}
    return dict(utterances=len(expected), excluded=corpus["excluded_over_30s"], matched_historical_starts=len(seen),
                historical_best=best, median_ms=medians, meets_record=all(m <= best["median_ms"] for m in medians["graph"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    result = report(args.archive.resolve(), args.current.resolve())
    print(json.dumps(result, indent=2))
    if not result["meets_record"]:
        raise SystemExit(1)
