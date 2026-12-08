"""Compare one four-task service replay with archived starts on the same workload."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from replays.benchmarks.decoder_contention.coincident_report import compare, summarize


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        return json.load(stream)


def runs(value):
    if isinstance(value, dict):
        if "audio_chunks" in value and "peers" in value:
            yield value
        else:
            for item in value.values():
                if isinstance(item, (list, dict)):
                    yield from runs(item)
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, (list, dict)):
                yield from runs(item)


def workload(run):
    fields = ("workload", "peer_arrivals", "response_target_ms", "slice_ms", "profile",
              "stream_priority", "peer_priorities", "audio_sha256",
              "generated_tokens_per_request", "embedding_input_sha256", "reservations")
    models = [plan.partition("@")[0] for plan in run.get("plans", [])]
    arrivals = [(row["due_s"], row["audio_end_s"]) for row in run["audio_chunks"]]
    peers = sorted((row["role"], row["due_s"]) for row in run.get("peers", []))
    placement = run.get("role_cpus", {})
    affinity = [sorted(run.get("worker_cpus") or placement.get(role, []))
                for role in ("generation", "asr", "embedding", "decision")]
    return [models, arrivals, peers, affinity, run.get("journal_enabled", False), *(run.get(key) for key in fields)]


def metrics(run):
    values = summarize([run])
    result = {role + "_p95_ms": value for role, value in values["scheduled_to_completion_p95_ms"].items()}
    result["generation_tok_s"] = values["generation_tokens_per_active_s"]
    return result


def meets_record(metric, value, record):
    return value >= record if metric == "generation_tok_s" else value <= record


def report(archive, directory, current):
    current_key = workload(current)
    compare({"current": [current]}, current)
    seen = set()
    best = {}
    for path in sorted(archive.rglob("*")):
        if path.is_relative_to(directory) or not path.name.endswith((".json", ".json.gz")):
            continue
        for index, run in enumerate(runs(read(path))):
            if workload(run) != current_key:
                continue
            # Only correct runs that held their fixed grants can set a performance record.
            if not all(run.get(key) for key in ("fixed_grants_unchanged", "cancellation_checked",
                                                "all_peers_match_isolated", "final_tokens_match_one_shot")):
                continue
            compare({"historical": [run]}, current)
            digest = hashlib.sha256(json.dumps(run, sort_keys=True).encode()).digest()
            if digest in seen:
                continue
            seen.add(digest)
            for key, value in metrics(run).items():
                previous = best.get(key)
                if previous is None or (value != previous["value"] and meets_record(key, value, previous["value"])):
                    best[key] = dict(value=value, source=str(path.relative_to(archive)), run=index)
    if not best:
        raise ValueError("no matching historical four-task replay")
    rates = metrics(current)
    return dict(matched_starts=len(seen), current=rates, historical=best,
                meets_record={k: meets_record(k, value, best[k]["value"]) for k, value in rates.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("current", type=Path, help="one JSON service replay; exclude its directory from history")
    parser.add_argument("--require-highs", action="store_true", help="fail if any latency or throughput misses its prior best")
    args = parser.parse_args()
    result = report(args.archive.resolve(), args.current.resolve().parent, read(args.current))
    print(json.dumps(result, indent=2))
    if args.require_highs and not all(result["meets_record"].values()):
        raise SystemExit(1)
