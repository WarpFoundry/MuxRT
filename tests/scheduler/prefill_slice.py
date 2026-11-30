"""Replay a decision arriving inside a long paged prefill on a single GPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import os
from pathlib import Path
from statistics import median
import tempfile
import time

from tests.runtime.package_checkpoints import serve
from tests.integration.service import ROOT, call, chat


def interleave_decode(sock, log, long, control):
    short = chat("decode", "List the integers from 1 to 100 in ascending order.", 28)
    short["input"]["return_usage"] = True
    reference = call(sock, dict(short, id="decode-control"))["ok"]
    with ThreadPoolExecutor(1) as pool:
        running = pool.submit(call, sock, short)
        until = time.monotonic() + 10
        while True:
            # Wait for the first generated token before submitting the long prompt.
            processed = 0
            for line in log.read_text().splitlines():
                if not line.endswith("}"):
                    continue
                row = json.loads(line)
                fields = row["fields"]
                if (
                    row["event"] == "worker_command"
                    and fields.get("request_id") == "decode"
                    and fields.get("op") == "tick"
                ):
                    processed += fields.get("tokens") or 0
            if processed > reference["usage"]["input_tokens"]:
                break
            assert not running.done() and time.monotonic() < until
            time.sleep(0.005)
        added = call(sock, dict(long, id="later-prompt"))
        live = running.result()
    assert live["ok"] == reference and added["ok"] == control
    fills = [r for r in added["trace"] if r["phase"] == "prefill"]
    decode = [r for r in live["trace"] if r["phase"] == "decode"]
    between = sum(
        fills[0]["finish_us"] <= r["dispatch_us"] < fills[-1]["finish_us"]
        for r in decode
    )
    assert between > 0 and decode[0]["finish_us"] < fills[0]["dispatch_us"], (
        between,
        len(fills),
    )
    return dict(
        prefill_turns=len(fills),
        decode_turns_between_prefill_blocks=between,
        both_outputs_match_isolated=True,
    )


def run(root, catalog, binary, scale, verify_decode):
    cfg = deepcopy(catalog)
    if scale is None:
        cfg.pop("step_slice_ms", None)
    else:
        cfg["step_slice_ms"] = scale
    qwen = next(p for p in cfg["plans"] if p["model"] == "Qwen3.5-0.8B")
    assert qwen["options"]["kv_page_tokens"] and not qwen["options"].get(
        "prefix_cache_mib"
    )
    maximum = qwen["chunk"]
    prompt = "Count the red words in this list. " + "blue red green gold " * 52
    long = chat("background", prompt, 5)
    long["input"]["return_usage"] = True
    decision = dict(
        id="decision",
        model="kev-0.8b",
        task="classify",
        priority=8,
        trace=True,
        input=dict(
            state="The parcel was delivered to Marie.",
            question="Who received the parcel?",
            options=["David", "Marie"],
        ),
    )
    logdir = root / "logs"
    env = dict(
        os.environ,
        MUXRT_POLICY="interactive",
        HF_HUB_OFFLINE="1",
        MUXRT_LOG_DIR=str(logdir),
        MUXRT_LOG_LEVEL="debug",
    )
    with serve(
        root,
        cfg,
        env,
        binary=binary,
    ) as sock:
        warm = call(sock, chat("warm", "How many? " + "one two " * 60, 1))
        assert "ok" in warm, warm
        control = call(sock, dict(decision, id="control"))["ok"]
        samples = [
            contend(sock, qwen, long, decision, control, maximum, scale)
            for _ in range(5)
        ]
        first = samples[0]
        isolated = call(sock, dict(long, id="isolated-prefill"))["ok"]
        assert first["output"] == isolated
        first["generation_matches_isolated"] = True
        assert all(
            row["output"] == first["output"]
            and row["decision_choice"] == first["decision_choice"]
            for row in samples
        )
        if verify_decode:
            first["decode_replay"] = interleave_decode(
                sock, logdir / "muxrt.jsonl", long, isolated
            )
        first["decision_wait_samples_ms"] = [row["decision_wait_ms"] for row in samples]
        first["decision_wait_median_ms"] = median(first["decision_wait_samples_ms"])
        first["background_elapsed_median_ms"] = median(
            row["background_elapsed_ms"] for row in samples
        )
        first["decision_max_abs_vs_isolated"] = max(
            row["decision_max_abs_vs_isolated"] for row in samples
        )
        return first


def contend(sock, qwen, long, decision, control, maximum, scale):
    with ThreadPoolExecutor(1) as pool:
        f = pool.submit(call, sock, long)
        until = time.monotonic() + 5
        while (
            call(sock, {"instances": True})["instances"][qwen["id"]]["state"] != "busy"
        ):
            assert not f.done() and time.monotonic() < until
        front = call(sock, decision)
        back = f.result()
    assert "ok" in front and "ok" in back, (front.get("error"), back.get("error"))
    chosen = front["ok"]
    delta = max(
        abs(a - b)
        for a, b in zip(chosen["probabilities"], control["probabilities"], strict=True)
    )
    assert chosen["option_index"] == control["option_index"] and delta < 0.005, (
        chosen,
        control,
    )
    prefill = [r for r in back["trace"] if r["phase"] == "prefill"]
    assert all(0 < r["tokens"] <= maximum for r in prefill)
    assert sum(r["tokens"] for r in prefill) == back["ok"]["usage"]["input_tokens"]
    assert (
        prefill[0]["finish_us"]
        <= front["trace"][0]["dispatch_us"]
        < prefill[-1]["finish_us"]
    )
    grants = [r["resources"].get("step_budget_ms") for r in prefill]
    return dict(
        chunk=maximum,
        slice_ms=scale,
        prefill_tokens=[r["tokens"] for r in prefill],
        grants_ms=grants,
        prefill_turn_ms=[round(r["ms"], 2) for r in prefill],
        background_elapsed_ms=round(back["elapsed_ms"], 2),
        decision_wait_ms=round(front["first_dispatch_ms"], 2),
        decision_choice=chosen["option_index"],
        decision_probabilities=chosen["probabilities"],
        decision_max_abs_vs_isolated=delta,
        decision_during_prefill=True,
        output=back["ok"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path)
    a = parser.parse_args()
    catalog = json.loads(a.catalog.read_text())
    engine = ROOT / "target/release/muxrt"
    cases = [
        ("fixed", engine, None),
        ("short", engine, catalog["step_slice_ms"]),
        ("wide", engine, 3000),
    ]
    if a.baseline:
        cases.insert(0, ("before", a.baseline.resolve(), catalog["step_slice_ms"]))
    data = {}
    for key, binary, scale in cases:
        with tempfile.TemporaryDirectory() as tmp:
            data[key] = run(Path(tmp), catalog, binary, scale, key == "short")
    fixed = data["fixed"]
    for key, row in data.items():
        assert (
            row["output"] == fixed["output"]
            and row["decision_choice"] == fixed["decision_choice"]
        ), key
        assert (
            max(
                abs(a - b)
                for a, b in zip(
                    row["decision_probabilities"],
                    fixed["decision_probabilities"],
                    strict=True,
                )
            )
            < 0.005
        )
        if key in ("before", "fixed"):
            assert max(row["prefill_tokens"]) == row["chunk"] and all(
                g is None for g in row["grants_ms"]
            )
        else:
            assert all(g == row["slice_ms"] for g in row["grants_ms"])
    assert len(data["short"]["prefill_tokens"]) > len(fixed["prefill_tokens"])
    assert max(data["wide"]["prefill_tokens"]) > max(data["short"]["prefill_tokens"])

    a.output.write_text(json.dumps(data, indent=2) + "\n")
