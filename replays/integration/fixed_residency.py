"""Exercise fixed CUDA and Intel NPU deployments, shared host grants, and failure isolation."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

from tests.harness.package_checkpoints import serve
from tests.harness.service import ROOT, call


def run(args, root):
    peer = root / "second-classifier"
    peer.mkdir()
    for name in ("intel-npu.json", "mnist.blob"):
        (peer / name).symlink_to(args.npu / name)
    config = root / "deployment.json"
    config.write_text(
        json.dumps(
            {
                "models": [
                    {"path": str(args.gpu), "prewarm": False},
                    {"path": str(args.npu), "device": "npu", "prewarm": False},
                    {"path": str(peer), "device": "npu", "prewarm": False},
                ]
            }
        )
    )
    catalog = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                ROOT / "src/products/muxrt/tools/catalog.py",
                "--deployment",
                config,
                "--python",
                args.python,
            ]
        )
    )
    gpu, first, second = catalog["plans"]
    assert (
        gpu["compute"][0].startswith("cuda:") and first["compute"] == second["compute"]
    )
    assert first["compute"][0].startswith("npu:") and all(
        p["fixed_memory"] for p in catalog["plans"]
    )
    device = gpu["compute"][0]
    job = json.loads(args.request.read_text().splitlines()[0])
    reference = json.loads(
        (ROOT / "replays/evidence/intel-npu/release-gpu-npu.json").read_text()
    )["reference"]

    def classify(sock, p, id):
        res = call(sock, {**job, "id": id, "plan": p["id"], "model": p["model"]})
        scores = next(iter(res["ok"]["tensors"].values()))["values"]
        expected = next(iter(reference.values()))["values"]
        assert max(abs(a - b) for a, b in zip(scores, expected, strict=True)) <= 0.1
        return scores.index(max(scores))

    def sdk(path, p):
        return subprocess.run(
            [ROOT / "target/release/examples/stream_input", path, p["id"]],
            input=json.dumps({**job, "plan": p["id"], "model": p["model"]}) + "\n",
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def start(sock, p, ok=True):
        r = subprocess.run(
            [ROOT / "target/release/muxrt", "start", sock, p["id"]],
            check=False,
            capture_output=True,
            text=True,
            timeout=45,
        )
        assert (r.returncode == 0) == ok, (r.stdout, r.stderr)
        return json.loads(r.stdout) if ok else r.stderr

    def stop(sock, plan):
        stopped = subprocess.check_output(
            [ROOT / "target/release/muxrt", "stop", sock, plan["id"]], text=True
        )
        assert json.loads(stopped)["state"] == "stopping"
        deadline = time.monotonic() + 5
        while call(sock, {"instances": True})["instances"][plan["id"]]["state"] != "unloaded":
            assert time.monotonic() < deadline, "model failed to unload"
            time.sleep(0.02)

    log_dir = root / "journal"
    env = dict(os.environ, MUXRT_LOG_DIR=str(log_dir))
    report = {"placement": {p["model"]: p["compute"] for p in catalog["plans"]}}
    with serve(root, catalog, env) as sock:
        with ThreadPoolExecutor(3) as ex:
            starts = list(ex.map(lambda p: start(sock, p), catalog["plans"]))
        rows = [s["load_report"]["fixed_memory"] for s in starts]
        report["ready"] = rows
        assert (
            rows[0]["receipt"]["backed_bytes"] == rows[0]["receipt"]["pool_limit_bytes"]
        )
        assert all(r["receipt"]["resident_graphs"] == 1 for r in rows[1:])
        used = call(sock, {"resources": True})["domains"]
        host = sum(r["reserved_mib"].get("cpu:0", 0) for r in rows)
        assert (
            used["cpu:0"]["reserved_mib"] == host
            and used[device]["reserved_mib"] == rows[0]["reserved_mib"][device]
        )
        report["host_total_mib"] = host
        with ThreadPoolExecutor(3) as ex:
            for n in range(12):
                outs = [
                    ex.submit(classify, sock, p, f"digit-{n}-{j}")
                    for j, p in enumerate([first, second])
                ]
                embedding = ex.submit(
                    call,
                    sock,
                    {
                        "id": f"text-{n}",
                        "plan": gpu["id"],
                        "task": "embedding",
                        "input": {"texts": ["人工智能"] * (1 + n % 8)},
                    },
                )
                assert all(f.result() == 3 for f in outs)
                assert "ok" in embedding.result()
        assert (
            call(sock, {"resources": True})["domains"]["cpu:0"]["reserved_mib"] == host
        )
        log_rows = [
            json.loads(line)
            for line in (log_dir / "muxrt.jsonl").read_text().splitlines()
        ]
        spans = sorted(
            (
                x["time_us"] - x["fields"]["duration_us"],
                x["time_us"],
                x["fields"]["instance"]["model"],
            )
            for x in log_rows
            if x["event"] == "instance_loaded"
        )
        assert len(spans) == 3 and all(a[1] <= b[0] for a, b in pairwise(spans)), spans
        report["startup_ms"] = [
            {
                "model": m,
                "start": (a - spans[0][0]) / 1000,
                "ready": (b - spans[0][0]) / 1000,
            }
            for a, b, m in spans
        ]
        report["mixed_requests"] = 36
        path = root / "gpu-too-small.json"
        path.write_text(
            json.dumps(
                {
                    **catalog,
                    "devices": {
                        **catalog["devices"],
                        device: 2 * rows[0]["reserved_mib"][device] - 1,
                    },
                }
            )
        )
        refused = subprocess.run(
            [ROOT / "target/release/examples/stream_input", path, gpu["id"]],
            input="",
            text=True,
            check=False,
            capture_output=True,
            timeout=15,
        )
        assert refused.returncode and "shortfall 1 MiB" in refused.stderr, (
            refused.stderr
        )
        report["gpu_second_sdk_refused"] = refused.stderr.strip()
        for plan in catalog["plans"]:
            stop(sock, plan)
    pair = {**catalog, "plans": [first, second]}
    peak = rows[1]["reserved_mib"]["cpu:0"] + rows[2]["reserved_mib"]["cpu:0"]
    pair["devices"] = {**catalog["devices"], "cpu:0": peak - 1}
    with serve(root, pair, env) as sock:
        owner = start(sock, first)["host_cpu"]["pid"]
        failure = start(sock, second, False)
        assert "skipped_capacity" in failure
        pending = call(
            sock,
            {**job, "model": second["model"], "plan": second["id"], "id": "cold"},
            timeout=5,
        )
        assert (
            pending["error_kind"] == "launch_capacity_denied"
            and pending["shortfall_mib"] == 1
        )
        denial = sdk(root / "catalog.json", second)
        assert denial.returncode and "shortfall 1 MiB" in denial.stderr, denial.stderr
        assert classify(sock, first, "still-alive") == 3
        state = call(sock, {"instances": True})["instances"][first["id"]]
        assert state["host_cpu"]["pid"] == owner
        pair["devices"]["cpu:0"] = peak
        exact = root / "exact.json"
        exact.write_text(json.dumps(pair))
        success = sdk(exact, second)
        assert success.returncode == 0, success.stderr
        assert (
            json.loads(success.stdout)["ok"]["tensors"]
            == json.loads(
                (ROOT / "replays/evidence/intel-npu/release-gpu-npu.json").read_text()
            )["output"]
        )
        report["two_npu"] = {
            "combined_peak_mib": peak,
            "shortfall_mib": 1,
            "sdk_denial": denial.stderr.strip(),
            "service_denial": True,
            "existing_worker_survived": True,
            "exact_sdk_matches_reference": True,
        }
        stop(sock, first)
        assert start(sock, second)["host_cpu"]["pid"] != owner
        assert classify(sock, second, "after-owner-unload") == 3
        report["two_npu"]["owner_unload_releases_mib"] = rows[1]["reserved_mib"]["cpu:0"]
        stop(sock, second)
    pair["devices"]["cpu:0"] = peak // 2
    race = root / "race.json"
    race.write_text(json.dumps(pair))
    # Keep both SDK standard inputs open. The successful executable retains its worker
    # until we have observed the competing launch fail on exactly the same domain.
    procs = [
        subprocess.Popen(
            [ROOT / "target/release/examples/stream_input", race, p["id"], "--reuse"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for p in (first, second)
    ]
    try:
        until = time.monotonic() + 15
        while all(proc.poll() is None for proc in procs) and time.monotonic() < until:
            time.sleep(0.02)
        live = [i for i, proc in enumerate(procs) if proc.poll() is None]
        assert len(live) == 1
        winner = live[0]
        failed = procs[1 - winner].stderr.read()
        assert "admission denied" in failed, failed
        p = (first, second)[winner]
        out, err = procs[winner].communicate(
            json.dumps({**job, "model": p["model"], "plan": p["id"]}) + "\n", timeout=10
        )
        assert procs[winner].returncode == 0 and "ok" in json.loads(out), err
        report["simultaneous_sdk_launches"] = {
            "accepted": 1,
            "denied": 1,
            "capacity_mib": peak // 2,
        }
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("gpu", "npu", "request", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--python", required=True)
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result = run(a, Path(tmp))
    a.output.write_text(json.dumps(result, indent=2) + "\n")
