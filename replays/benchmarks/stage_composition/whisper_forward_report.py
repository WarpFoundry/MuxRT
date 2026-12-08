"""Compare Whisper stage choices with matched controls and frozen generation profiles."""

import argparse
import gzip
import json
from pathlib import Path

from replays.benchmarks.decoder_contention.coincident_report import compare
from replays.benchmarks.decoder_contention.stream_report import summarize


def audio_cost(run):
    chunk = run["audio_chunks"][-1]
    worker_times = [turn.get("worker_us") for turn in chunk["turns"]]
    return dict(arrival_to_delivery_ms=chunk["lag_ms"], first_wait_ms=chunk["first_wait_ms"],
                audio_dispatch_ms=chunk["asr_dispatch_ms"], between_turns_ms=chunk["between_turns_ms"],
                worker_ms=sum(worker_times) / 1000 if None not in worker_times else None,
                competing_ms=chunk["competing_dispatch_ms"])


def verify_run(run, frozen, speech, reference_peers):
    for key in ("profile", "response_target_ms", "slice_ms", "reservations", "audio_sha256",
                "partials", "final_tokens", "transcript", "generated_tokens_per_request"):
        assert run[key] == frozen[key], key
    assert run["cancellation_checked"] and run["fixed_grants_unchanged"]
    assert run["all_peers_match_isolated"] and run["final_tokens_match_one_shot"]
    assert [(r["role"], r["due_s"]) for r in run["peers"]] == reference_peers
    assert [r["due_s"] for r in run["audio_chunks"]] == [r["due_s"] for r in frozen["audio_chunks"]]
    bindings, = [v for v in run["stage_bindings"].values() if "selection" in v.get("decode", {})]
    assert bindings == speech
    assert sum(t["tokens"] for t in run["audio_chunks"][-1]["turns"]) == len(run["final_tokens"])


def report(directory):
    def read(path):
        with gzip.open(path, "rt") as stream:
            return json.load(stream)

    trials = read(directory / "trials.json.gz")
    historical = read(directory.parent / "draft-vocabulary/trials.json.gz")
    original = read(directory.parent / "bounded-turns/trials.json.gz")
    reference = original["fidelity"]["bounded"]
    output = {"service_cases": {}, "comparisons": {}, "diffusion": {}, "session_state": {}}
    for name, pair in trials["fidelity"].items():
        for arm in pair.values():
            assert arm["outputs"] == reference["outputs"]
            assert arm["fixed"]["reserved_mib"] == reference["fixed"]["reserved_mib"]
        output["service_cases"][name] = len(reference["outputs"])
    for group in trials["comparisons"]:
        pattern, width = group["pattern"], group["width"]
        frozen = (historical["paced"][f"pinned{width}"][0] if pattern == "paced" else
                  historical["coincident"]["shared_release"][f"combo{width}"][0])
        peers = [(p["role"], p["due_s"]) for p in frozen["peers"]]
        runs = {}
        for name, starts in group["arms"].items():
            rows = [trials["runs"][start] for start in starts]
            for run in rows:
                speech = (reference if name == "control" else trials["fidelity"][name]["bounded"])
                verify_run(run, frozen, speech["stages"], peers)
            runs[name] = rows
        coincident = compare(runs, frozen) if pattern == "coincident" else None
        output["comparisons"][group["name"]] = {
            name: dict(stream=summarize(rows, frozen["response_target_ms"]),
                       final_costs=[audio_cost(r) for r in rows],
                       **({"coincident": coincident["groups"][name]["pooled"]} if coincident else {}))
            for name, rows in runs.items()
        }
    baseline = original["diffusion"]["bounded"][0]
    for name, rows in trials["diffusion"].items():
        for run in rows:
            for field in ("token_ids", "latent", "transcript", "denoise_steps"):
                assert run[field] == baseline[field]
            assert sorted(run["fixed_grants"].values(), key=str) == sorted(baseline["fixed_grants"].values(), key=str)
            assert run["denoise_turns_during_stream"] > 0
        output["diffusion"][name] = [r["chunk_response_ms"][-1] for r in rows if r["staged"]]
    for name, rows in trials["session_state"].items():
        output["session_state"][name] = dict(positions=[r["position"] for r in rows],
            largest_logit_error=max(r["logit_max_abs"] for r in rows),
            largest_kv_error=max(r["kv_max_abs"] for r in rows))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(report(parser.parse_args().directory), indent=2))
