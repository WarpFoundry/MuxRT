"""Verify Whisper safe-point, memory and latency evidence from the archived trials."""

import gzip
import json
from math import ceil
from pathlib import Path
from statistics import median

from replays.benchmarks.decoder_contention.coincident_report import compare


DATA = Path(__file__).resolve().parents[2] / "evidence/stage-composition/mixed"


def timing(rows, key):
    values = sorted(r[key] for r in rows)
    return dict(median_ms=median(values), p95_ms=values[ceil(.95 * len(values)) - 1])


def report(raw, prior):
    whole, split = raw["fidelity"]["control"], raw["fidelity"]["bounded"]
    assert whole["outputs"] == split["outputs"] and len(whole["outputs"]) == 7
    assert raw["whole_compat"]["bounded"]["outputs"] == whole["outputs"]
    granted = whole["fixed"]["reserved_mib"]
    for arm in (whole, split):
        assert arm["fixed"]["reserved_mib"] == granted
        assert arm["fixed"]["receipt"]["peak_mib"] == 936
    states = raw["states"]
    assert [row["session"] for row in states["checked"]] == [3, 2, 0] and states["cancelled_session"] == 1
    exact = sum(row["exact_elements"] for row in states["checked"])
    gated = {}
    for key, run in raw["handoff"].items():
        phases = [t[2] for t in run["turns"]]
        expected = ["asr_encoder_layers", "forward", "asr_encode"] if key == "split" else ["asr_encode", "forward"]
        assert phases[:len(expected)] == expected
        assert run["speech"] == whole["outputs"]["full"]
        gated[key] = dict(order=expected, queue_ms=run["decision_wait_ms"])
    arrivals = {}
    for arm in ("whole", "split"):
        runs = [r for r in raw["arrivals"] if r["arm"] == arm]
        rows = [x for r in runs for x in r["samples"]]
        assert len(runs) == 2 and len(rows) == 64
        handoffs = 0
        for r in runs:
            assert r["fixed"]["reserved_mib"] == granted and r["audio"] == whole["outputs"]["full"]
        for x in rows:
            turns = x["speech_turns"]
            if turns[0][0] == "asr_encoder_layers":
                assert turns[1][0] == "asr_encode"
                assert turns[0][2] <= x["decision_dispatch_us"] <= x["decision_finish_us"] <= turns[1][1]
                handoffs += 1
        arrivals[arm] = dict(n=len(rows), handoffs=handoffs,
                             decision=timing(rows, "decision_wall_ms"), queue=timing(rows, "decision_queue_ms"),
                             speech=timing(rows, "audio_service_ms"),
                             decision_by_offset={ms: timing([r for r in rows if r["offset_ms"] == ms], "decision_wall_ms")
                                                 for ms in range(1, 9)})
    assert arrivals["whole"]["handoffs"] == 0 and arrivals["split"]["handoffs"] > 0
    mixed = compare(raw["mixed"], prior)
    for arm, runs in raw["mixed"].items():
        mixed["groups"][arm]["encoder_yields"] = sum(t["phase"] == "asr_encoder_layers" for r in runs
            for c in r["audio_chunks"] for t in c["turns"])
    assert [r["headroom_mib"] for r in raw["cloud"]] == [192, 224]
    assert all(r["fixed"]["reserved_mib"] == granted and r["output"] == whole["outputs"]["full"] for r in raw["cloud"])
    return dict(exact_cross_kv_elements=exact, gated=gated, arrivals=arrivals, mixed=mixed,
                reserved_mib=granted, pool_defaults=raw["resolution"], service_sha256=raw["service_sha256"])


if __name__ == "__main__":
    with gzip.open(DATA / "encoder-handoff/trials.json.gz", "rt") as f:
        raw = json.load(f)
    with gzip.open(DATA / "session-slots/trials.json.gz", "rt") as f:
        prior = json.load(f)["candidate"][0]
    print(json.dumps(report(raw, prior), indent=2))
