"""Check coincident arrivals and output fidelity across fixed-grant service runs."""

import argparse
from collections import Counter
import gzip
import json
from math import ceil, isfinite
from pathlib import Path


def percentile95(values):
    return sorted(values)[ceil(0.95 * len(values)) - 1]


def summarize(runs):
    roles = ("asr", "generation", "embedding", "decision")
    delays = {role: [] for role in roles}
    jitters = []
    generation_ms = 0
    tokens = 0
    misses = 0
    for run in runs:
        chunks = run["audio_chunks"]
        records = [("asr", row) for row in chunks]
        records.extend((row["role"], row) for row in run["peers"])
        # Each audio boundary has exactly one request of each role.
        arrivals = Counter((role, row["due_s"]) for role, row in records)
        assert arrivals == Counter((role, c["due_s"]) for c in chunks for role in roles)
        for role, row in records:
            lag = 1000 * (row["completed_s"] - row["due_s"])
            delays[role].append(lag)
            jitters.append(1000 * (row["submitted_s"] - row["due_s"]))
            if role == "asr":
                misses += lag > run["response_target_ms"]
            if role == "generation":
                generation_ms += row["elapsed_ms"]
                tokens += len(run["generation_tokens"][0])
    return dict(
        requests={role: len(values) for role, values in delays.items()},
        scheduled_to_completion_p95_ms={role: percentile95(values) for role, values in delays.items()},
        scheduled_to_completion_max_ms={role: max(values) for role, values in delays.items()},
        max_submission_lateness_ms=max(jitters),
        audio_deadline_misses=misses,
        generation_tokens_per_active_s=1000 * tokens / generation_ms,
    )


def blocking_turns(run, waiting, begin_us, end_us):
    """Intersect recorded worker turns with one host queue interval on the dispatcher clock."""
    hits = []
    for row in (*run["audio_chunks"], *run["peers"]):
        if row is waiting:
            continue
        role = row.get("role", "asr")
        turns = row.get("turns", ()) if role == "asr" else row.get(role + "_turns", ())
        for turn in turns:
            if "dispatch_us" not in turn or "finish_us" not in turn:
                continue
            start, finish = turn["dispatch_us"], turn["finish_us"]
            overlap = min(end_us, finish) - max(begin_us, start)
            if overlap > 0:
                accepted = waiting.get("accepted_us")
                arrival_order = {}
                if accepted is not None and row.get("accepted_us") is not None and start == row.get("first_dispatch_us"):
                    arrival_order["owner_accept_minus_waiter_us"] = row["accepted_us"] - accepted
                hits.append(dict(role=role, due_s=row["due_s"], phase=turn["phase"],
                                 dispatch_us=start, turn_us=finish - start, overlap_us=overlap,
                                 **({"dispatch_minus_accept_us": start - accepted} if accepted is not None else {}),
                                 **arrival_order, work=turn.get("work"), worker_step_us=turn.get("worker_us"),
                                 **{k: turn[k] for k in ("worker_open_us", "worker_append_us") if k in turn}))
    return sorted(hits, key=lambda turn: turn["dispatch_us"])


def tail_arrival(runs, role):
    """Attribute the actual nearest-rank P95 request on the same client clock."""
    arrivals = []
    for start, run in enumerate(runs, 1):
        rows = run["audio_chunks"] if role == "asr" else (p for p in run["peers"] if p["role"] == role)
        for row in rows:
            elapsed = 1000 * (row["completed_s"] - row["due_s"])
            arrivals.append((elapsed, start, row))
    arrivals.sort(key=lambda item: item[0])
    elapsed, start, row = arrivals[ceil(0.95 * len(arrivals)) - 1]
    speech = role == "asr"
    queue = row["first_wait_ms"] if speech else row["queue_ms"]
    service = row["service_elapsed_ms"] if speech else row["elapsed_ms"]
    result = dict(start=start, due_s=row["due_s"], client_ms=elapsed,
                  submitted_late_ms=1000 * (row["submitted_s"] - row["due_s"]),
                  first_wait_ms=queue, after_first_dispatch_ms=service - queue)
    if "first_dispatch_us" in row:
        end = row["first_dispatch_us"]
        result["recorded_blocking_turns"] = blocking_turns(
            runs[start - 1], row, row.get("accepted_us", end - 1000 * queue), end)
    if speech:
        result.update(dispatch_ms=row["asr_dispatch_ms"], between_turns_ms=row["between_turns_ms"])
    else:
        result["queue_overlap_ms"] = row["queue_overlap_ms"]
        if "dispatch_ms" in row:
            result["dispatch_ms"] = row["dispatch_ms"]
    return result


def report(folder):
    groups = {}
    for name in ("old", "current-whole", "current"):
        with gzip.open(folder / (name + ".json.gz"), "rt") as src:
            groups[name] = json.load(src)
    return compare(groups, groups["old"][0])


def compare(groups, reference):
    largest_error = 0
    for runs in groups.values():
        for run in runs:
            assert run["peer_arrivals"] == "coincident" and run["fixed_grants_unchanged"]
            assert run["cancellation_checked"] and run["all_peers_match_isolated"]
            assert run["final_tokens_match_one_shot"]
            assert run.get("embedding_input_sha256") == reference.get("embedding_input_sha256")
            for key in ("slice_ms", "reservations", "response_target_ms", "profile", "audio_sha256",
                        "partials", "transcript", "final_tokens", "decision_control", "generation_tokens"):
                assert run[key] == reference[key], key
            assert [c["due_s"] for c in run["audio_chunks"]] == [c["due_s"] for c in reference["audio_chunks"]]
            assert len(run["generation_tokens"]) == 1
            assert len(run["generation_tokens"][0]) == run["generated_tokens_per_request"]
            actual, frozen = run["embedding_control"], reference["embedding_control"]
            assert {k: v for k, v in actual.items() if k != "vectors"} == {
                k: v for k, v in frozen.items() if k != "vectors"
            }, "embedding metadata"
            for v, w in zip(actual["vectors"], frozen["vectors"], strict=True):
                for a, b in zip(v, w, strict=True):
                    error = abs(a - b)
                    assert isfinite(error), "non-finite embedding"
                    largest_error = max(largest_error, error)
    assert largest_error < 1e-6, largest_error
    return dict(audio_target_ms=reference["response_target_ms"], max_embedding_abs_error=largest_error,
                groups={name: dict(pooled=summarize(runs), starts=[summarize([r]) for r in runs])
                        for name, runs in groups.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(report(parser.parse_args().folder), indent=2))
