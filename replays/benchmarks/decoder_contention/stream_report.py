"""Compare warm stream replays with identical arrivals, models and fixed grants."""

import argparse
import json
from pathlib import Path
from statistics import median


def summarize(runs, target):
    chunks = [c for run in runs for c in run["audio_chunks"]]
    peers = [p for run in runs for p in run["peers"]]
    jobs = [p for p in peers if p["role"] == "generation"]
    output_tokens = sum(
        run["generated_tokens_per_request"]
        * sum(p["role"] == "generation" for p in run["peers"])
        for run in runs
    )

    def role_median(role, field):
        return median(p[field] for p in peers if p["role"] == role)

    return dict(
        chunks=len(chunks),
        above_target=sum(c["lag_ms"] > target for c in chunks),
        preview_ms=[
            [
                chunk["lag_ms"]
                for chunk, partial in zip(
                    run["audio_chunks"][:-1], run["partials"], strict=True
                )
                if partial["transcribed_samples"] == partial["accepted_samples"]
            ]
            for run in runs
        ],
        final_ms=[run["audio_chunks"][-1]["lag_ms"] for run in runs],
        final_competing_generation_ms=[
            run["audio_chunks"][-1]["competing_dispatch_ms"].get("generation", 0)
            for run in runs
        ],
        decision_median_wait_ms=role_median("decision", "queue_ms"),
        embedding_median_elapsed_ms=role_median("embedding", "elapsed_ms"),
        generation_tokens_per_active_second=output_tokens
        * 1000
        / sum(p["elapsed_ms"] for p in jobs),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()

    def read(name):
        return json.loads((args.directory / (name + ".json")).read_text())

    solo = read("isolated")
    off, on = [read("off1"), read("off2")], [read("on1"), read("on2")]
    target = on[0]["response_target_ms"]
    assert target > 0
    assert all(r["response_target_ms"] == target for r in on)
    assert all(r["response_target_ms"] is None for r in off)
    for run in off + on:
        for key in (
            "plans",
            "reservations",
            "audio_sha256",
            "partials",
            "final_tokens",
            "slice_ms",
            "generated_tokens_per_request",
        ):
            assert run[key] == solo[key], key
        assert run["cancellation_checked"] and run["fixed_grants_unchanged"]
        assert run["all_peers_match_isolated"] and run["final_tokens_match_one_shot"]
        assert [p["due_s"] for p in run["audio_chunks"]] == [
            p["due_s"] for p in solo["audio_chunks"]
        ]
        assert [(p["role"], p["due_s"]) for p in run["peers"]] == [
            (p["role"], p["due_s"]) for p in off[0]["peers"]
        ]
    print(
        json.dumps(
            dict(
                target_ms=target, off=summarize(off, target), on=summarize(on, target)
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
