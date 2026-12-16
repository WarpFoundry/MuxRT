"""Compare two scheduling policies under pressure with every session slot occupied."""
import argparse
from collections import defaultdict
import gzip
import json
import os
from pathlib import Path
from statistics import median

from live_kv import collect


def measure(row, references):
    replies = row["replies"]
    plans = set()
    turns = defaultdict(list)
    gaps = []
    first = min(v["request_accepted_us"] for v in replies.values())
    last = max(v["trace"][-1]["finish_us"] for v in replies.values())
    if len(replies) != 8:
        raise ValueError("missing stream")
    for group, length in (("held", 96), ("front", 64)):
        cohort = [replies[group + str(i)] for i in range(4)]
        plan = cohort[0]["plan"]
        plans.add(plan)
        for i, v in enumerate(cohort):
            if v["plan"] != plan or v["ok"]["token_ids"] != references[plan, i][:length]:
                raise ValueError("changed plan or output")
            emitted = []
            for step in v["trace"]:
                turns[step["turn"]].append(step)
                if step["tokens"]:
                    emitted.append(step["finish_us"])
            if len(emitted) != length:
                raise ValueError("incomplete trace")
            if group == "held":
                if not emitted[11] <= replies["front0"]["request_accepted_us"] < emitted[-1]:
                    raise ValueError("incorrect arrival")
            else:
                gaps.extend(b - a for a, b in zip(emitted, emitted[1:]))
    if len(plans) != 2:
        raise ValueError("expected two models")
    waits = 0
    for batch in turns.values():
        blocked = [t for t in batch if t["phase"] == "cache_wait"]
        if not blocked:
            continue
        if (len(batch) != 4 or len(blocked) != 1 or blocked[0]["tokens"]
                or blocked[0]["resources"]["cache_wait_domain"] != row["device"]
                or sum(t["tokens"] for t in batch) != 3):
            raise ValueError("expected one blocked row and three advancing peers")
        waits += 1
    if not waits:
        raise ValueError("no active cache exchange")
    life = max(replies.values(), key=lambda v: v["trace"][-1]["finish_us"])["instance_lifecycle"]
    for plan in plans:
        owner = life[plan]
        if ("last_unload" in owner or "last_park" in owner
                or owner["last_memory_trim"]["report"]["cache_released_mib"] != 64
                or owner["last_cache_grant"]["granted_mib"] != 64):
            raise ValueError("unexpected instance lifecycle")
    return dict(waits=waits, total_ms=(last - first) / 1000,
                front_ms=max(replies[f"front{i}"]["elapsed_ms"] for i in range(4)),
                front_p99_ms=sorted(gaps)[len(gaps) * 99 // 100] / 1000)


def verify(paths):
    references, results = {}, defaultdict(list)
    identity = None
    for path in paths:
        panels = json.loads(gzip.decompress(path.read_bytes()))
        if set(panels) != {"interactive", "interactive-resident"}:
            raise ValueError("expected both policies")
        for side, panel in panels.items():
            files = panel["files"]
            if len(files) != 2 or len({f["worker"] for f in files.values()}) != 1:
                raise ValueError("expected one shared worker")
            seen = set()
            for row in panel["rows"]:
                key = panel["host"], files, row["device"], row["budget"]
                if identity is not None and identity != key:
                    raise ValueError("host, artifacts or device budget changed")
                identity = key
                replies = row["replies"]
                plan = replies["held0"]["plan"]
                mode = row["mode"]
                if (mode, plan) in seen:
                    raise ValueError("duplicate run")
                seen.add((mode, plan))
                if mode == "control":
                    if len(replies) != 4:
                        raise ValueError("invalid fixed control")
                    for i in range(4):
                        v = replies[f"held{i}"]
                        tokens = v["ok"]["token_ids"]
                        if (v["plan"] != plan or len(tokens) != 96
                                or references.setdefault((plan, i), tokens) != tokens):
                            raise ValueError("changed fixed control")
                else:
                    results[plan, side].append(measure(row, references))
            if seen != {(m, p) for m in ("control", "session") for p in files}:
                raise ValueError("missing direction")
    for (plan, side), rows in sorted(results.items()):
        print(plan.split("@")[0], side,
              {k: round(median(r[k] for r in rows), 3) for k in rows[0]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--run", type=Path, nargs=3, metavar=("HOST", "WORKER", "CATALOG"))
    parser.add_argument("--resident-first", action="store_true")
    args = parser.parse_args()
    if args.run:
        if len(args.paths) != 1 or os.getenv("MUXRT_COOPERATIVE_YIELD") != "1":
            parser.error("use one output file and cooperative yields")
        host, worker, catalog = (p.resolve() for p in args.run)
        order = ["interactive", "interactive-resident"]
        if args.resident_first:
            order.reverse()
        data = {side: collect(host, worker, catalog, ("control", "session"), saturated=True, policy=side)
                for side in order}
        args.paths[0].write_bytes(gzip.compress(json.dumps(data).encode(), mtime=0))
    verify(args.paths)
