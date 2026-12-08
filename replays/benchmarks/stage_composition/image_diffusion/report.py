"""Check archived prepared DDIM trials against direct and frozen image references."""

import gzip
import json
from math import ceil
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parents[3] / "evidence/stage-composition/image-diffusion"


def load(path):
    with gzip.open(path, "rt") as source:
        return json.load(source)


def stats(rows):
    values = sorted(rows)
    return dict(n=len(values), median_ms=median(values), p95_ms=values[ceil(0.95 * len(values)) - 1])


def hashes(rows):
    return {(r["seed"], r["steps"]): r["image_sha256"] for r in rows}


def summarize(trials, frozen, audio):
    states = trials["states"]
    assert sorted(r["checked_steps"] for r in states if r["length"] == r["checked_steps"]) == list(range(1, 51))
    summary = dict(checked_steps=sum(r["checked_steps"] for r in states),
                   original_open_us=median(r["original_open_us"] for r in states),
                   prepared_open_us=median(r["prepared_open_us"] for r in states))
    reference = hashes(frozen["direct"]["samples"])
    binary = trials["solo"]["service_sha256"]
    reserved = frozen["arms"][0]["fixed"]["reserved_mib"]
    for index, replay in enumerate([trials["solo"], *trials.get("short", [])]):
        direct = replay["direct"]["samples"]
        assert replay["service_sha256"] == binary and hashes(direct[:6]) == reference
        expected = hashes(direct)
        assert len(expected) == len(direct) == (38 if index else 6)
        groups = {}
        for arm in replay["arms"]:
            provider, = arm["bindings"]["denoise"].values()
            assert arm["fixed"]["reserved_mib"] == reserved
            assert len(arm["solo"]) == len(direct)
            for row, case in zip(arm["solo"], direct, strict=True):
                assert (row["seed"], row["steps"], row["sha256"]) == (case["seed"], case["steps"], case["image_sha256"])
            assert len(arm["overlapping"]) == 2
            for row in arm["overlapping"]:
                assert row["sha256"] == expected[row["seed"], row["steps"]]
            groups.setdefault(provider, []).append(arm)
        if index:
            assert all(r["steps"] == 1 for r in direct[6:])
            panel = {"direct": stats(r["ms"] for r in direct[6:])}
            for provider, arms in groups.items():
                panel[provider] = stats(r["ms"] for a in arms for r in a["solo"][6:])
                if "cold_request_ms" in arms[0]:
                    panel[provider]["first_request_ms"] = [a["cold_request_ms"] for a in arms]
            summary.setdefault("one_step_untraced", []).append(panel)
        else:
            summary["solo_ms_by_steps"] = {
                provider: {steps: median(r["ms"] for arm in arms for r in arm["solo"] if r["steps"] == steps)
                           for steps in (1, 8, 12, 50)} for provider, arms in groups.items()}
            summary["pool_used_bytes"] = {
                provider: [a["fixed"]["receipt"]["used_bytes"] for a in arms] for provider, arms in groups.items()}
    summary["mixed"] = []
    for run in trials["mixed"]:
        assert run["latent"] == audio["latent"] and run["token_ids"] == audio["token_ids"]
        assert run["transcript"] == audio["transcript"] and run["denoise_steps"] == len(run["denoise_turn_us"]) == 576
        assert len(run["chunk_response_ms"]) == 6 and run["denoise_turns_during_stream"] > 0
        assert sorted(run["fixed_grants"].values(), key=str) == sorted(audio["fixed_grants"].values(), key=str)
        summary["mixed"].append(dict(seconds=run["total_seconds"], final_audio_ms=run["chunk_response_ms"][-1]))
    return summary


if __name__ == "__main__":
    frozen = load(DATA / "solo.json.gz")
    audio = load(DATA / "mixed.json.gz")[0]
    results = {name: summarize(load(DATA / "prepared" / file), frozen, audio)
               for name, file in [("prepared", "trials.json.gz"), ("full_step_only", "full-step-ablation.json.gz")]}
    print(json.dumps(results, indent=2))
