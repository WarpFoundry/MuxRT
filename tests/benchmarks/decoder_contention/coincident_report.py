"""Check coincident arrivals and output fidelity across fixed-grant service runs."""

import argparse
from collections import Counter
import gzip
import json
from math import ceil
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
            for key in ("slice_ms", "reservations", "response_target_ms", "profile", "audio_sha256",
                        "partials", "final_tokens", "decision_control", "generation_tokens"):
                assert run[key] == reference[key], key
            assert [c["due_s"] for c in run["audio_chunks"]] == [c["due_s"] for c in reference["audio_chunks"]]
            assert len(run["generation_tokens"]) == 1
            assert len(run["generation_tokens"][0]) == run["generated_tokens_per_request"]
            for v, w in zip(run["embedding_control"]["vectors"], reference["embedding_control"]["vectors"], strict=True):
                largest_error = max(largest_error, max(abs(a - b) for a, b in zip(v, w, strict=True)))
    assert largest_error < 1e-6, largest_error
    return dict(audio_target_ms=reference["response_target_ms"], max_embedding_abs_error=largest_error,
                groups={name: dict(pooled=summarize(runs), starts=[summarize([r]) for r in runs])
                        for name, runs in groups.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(report(parser.parse_args().folder), indent=2))
