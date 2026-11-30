"""Verify peer admission, sealed-prefix sharing and outputs in a 1 MiB physical KV pool."""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

from tests.scheduler.device_headroom import catalog
from tests.runtime.package_checkpoints import serve
from tests.integration.service import ROOT, call


def request(name, ids):
    return {
        "id": name,
        "task": "next-token",
        "trace": True,
        "input": {"input_ids": ids, "select_ids": [17, 18, 19]},
    }


def run_batch(path, jobs):
    run = subprocess.run(
        [ROOT / "target/release/muxrt", "run", path],
        input="".join(json.dumps(job) + "\n" for job in jobs),
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    return {row["id"]: row for row in map(json.loads, run.stdout.splitlines())}


def concurrency(results):
    intervals = {}
    events = []
    for name, row in results.items():
        steps = [step for step in row["trace"] if step["phase"] == "prefill"]
        intervals[name] = {
            "first_prefill_us": steps[0]["dispatch_us"],
            "final_prefill_us": steps[-1]["finish_us"],
            "peak_reported_page_bytes": max(
                s["resources"]["kv_pages"]["allocated_bytes"] for s in steps
            ),
        }
        events.extend([(steps[0]["dispatch_us"], 1), (steps[-1]["finish_us"], -1)])
    live = peak = 0
    for _, change in sorted(events):
        live += change
        peak = max(peak, live)
    return {"peak_sessions": peak, "intervals": intervals}


def replay(model, python, root):
    flags = (
        model,
        "--gpu-only",
        "--context",
        "256",
        "--kv-page-tokens",
        "8",
        "--kv-pool-mib",
        "1",
        "--chunk",
        "8",
        "--python",
        python,
    )
    config = catalog(*flags)
    jobs = [
        request(f"q{i}", [20 + j + 5 * i for j in range(n)])
        for i, n in enumerate((72, 67, 70))
    ]
    small = [request("short-" + str(i), list(range(i, i + 24))) for i in range(3)]
    path = root / "catalog.json"
    path.write_text(json.dumps(config))
    constrained = run_batch(path, jobs)
    concurrent = run_batch(path, small)
    with serve(root, config, os.environ.copy()) as sock:
        for req in jobs + small:
            actual = (constrained | concurrent)[req["id"]]
            assert actual.get("ok") == call(sock, req)["ok"], actual

    by_job = {}
    for key, row in constrained.items():
        waits = [
            step["resources"]["owner"]
            for step in row["trace"]
            if step["phase"] == "open_wait"
        ]
        assert len(waits) == len(set(waits))
        for owner in waits:
            release = constrained[owner]["trace"][-1]["finish_us"]
            assert (
                next(s for s in row["trace"] if s["phase"] == "prefill")["dispatch_us"]
                >= release
            )
        peak = max(
            step["resources"]["kv_pages"]["allocated_bytes"]
            for step in row["trace"]
            if step["phase"] == "prefill"
        )
        assert peak <= 1048576
        by_job[key] = {
            "waits_for": waits,
            "peak_page_bytes": peak,
            "logp": row["ok"]["logp"],
        }
    assert any(row["waits_for"] for row in by_job.values())
    traces = [row["trace"] for row in concurrent.values()]
    assert all(all(step["phase"] == "prefill" for step in trace) for trace in traces)
    assert max(t[0]["dispatch_us"] for t in traces) < min(
        t[-1]["finish_us"] for t in traces
    )

    int8_config = catalog(*flags, "--kv-format", "int8-token-head")
    path.write_text(json.dumps(int8_config))
    packed = run_batch(path, jobs)
    with serve(root, int8_config, os.environ.copy()) as sock:
        for req in jobs:
            assert packed[req["id"]]["ok"] == call(sock, req)["ok"]
    peaks = {"bf16": concurrency(constrained), "int8_token_head": concurrency(packed)}
    assert {fmt: v["peak_sessions"] for fmt, v in peaks.items()} == {
        "bf16": 1,
        "int8_token_head": 2,
    }, peaks
    assert all(
        row["peak_reported_page_bytes"] <= 1048576
        for fmt in peaks.values()
        for row in fmt["intervals"].values()
    )

    # The worker protocol can hold both opens before either branch advances.
    shared = catalog(
        *flags, "--prefix-cache-mib", "256", "--prefix-share-scope", "local"
    )
    (plan,) = shared["plans"]
    plugin = shared["plugins"][plan["plugin"]]
    command = [plugin["program"], *plugin["args"]]
    prefix = list(range(56))
    branches = [
        request(name, prefix + [tail] * 8)
        for name, tail in [("left", 150), ("right", 320)]
    ]
    with serve(root, config, os.environ.copy()) as sock:
        controls = [call(sock, req)["ok"] for req in branches]

    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as worker:

        def invoke(op, **kwargs):
            worker.stdin.write(json.dumps(dict(op=op, **kwargs)) + "\n")
            worker.stdin.flush()
            row = json.loads(worker.stdout.readline())
            assert "ok" in row, row
            return row["ok"]

        try:
            invoke("hello")
            invoke("load", plan=plan)
            warm = request("seed", prefix + [650])
            for req in [warm, *branches]:
                req["input"]["prefix_share_scope"] = "local"
            invoke("open", request=warm)
            while invoke("tick", id="seed")["output"] is None:
                pass
            for req in branches:
                invoke("open", request=req)
            hits = []
            for req, control in zip(branches, controls, strict=True):
                row = invoke("tick", id=req["id"])
                assert row["output"] == control
                hits.append(row["telemetry"]["prefix_hit_tokens"])
            assert hits == [56, 56], hits
        finally:
            worker.stdin.close()
            worker.wait(timeout=20)
    return {
        "device": plan["compute"][0],
        "kv_pool_bytes": 1048576,
        "requests": by_job,
        "long_requests": peaks,
        "input_tokens": [len(req["input"]["input_ids"]) for req in jobs],
        "page_width": 8,
        "model": plan["model"],
        "three_small_requests_overlap": True,
        "prefix_hit_tokens": hits,
        "all_outputs_match_independent_execution": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("model", "python", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        report = replay(args.model.resolve(), args.python.resolve(), Path(directory))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
