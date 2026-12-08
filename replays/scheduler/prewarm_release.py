"""Hold a real GPU unload receipt while an NPU model asks to use the same host budget."""

import argparse
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import sys
import tempfile

from replays.runtime.compute_health import wait_for
from tests.harness.intel_npu import classify_sample
from tests.harness.package_checkpoints import serve
from tests.harness.service import ROOT, call


@contextmanager
def held_worker(sock, logs, plan_id):
    def pid():
        for path in logs.glob("*.jsonl"):
            for line in path.read_text().splitlines(keepends=True):
                if line.endswith("\n"):
                    event = json.loads(line)
                    if (
                        event["event"] == "instance_loaded"
                        and event["fields"]["instance"]["plan"] == plan_id
                    ):
                        return event["fields"]["worker_pid"]

    worker = wait_for(pid, bool)
    # Verify that the selected PID belongs to this private service. Keep a stable signal handle.
    with socket.socket(socket.AF_UNIX) as client:
        client.connect(str(sock))
        server, _, _ = struct.unpack(
            "3i", client.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
        )
    fd = os.pidfd_open(worker)
    try:
        assert os.getpgid(worker) == server
        signal.pidfd_send_signal(fd, signal.SIGSTOP)
        try:
            yield
        finally:
            signal.pidfd_send_signal(fd, signal.SIGCONT)
    finally:
        os.close(fd)


def trial(folder, config, sample, binary, old):
    folder.mkdir()
    logs = folder / "logs"
    env = os.environ | {
        "MUXRT_CACHE": str(folder / "cache"),
        "MUXRT_LOG_DIR": str(logs),
        "MUXRT_LOG_LEVEL": "debug",
    }
    (gpu,) = [p for p in config["plans"] if p["model"] == "cuda-queue"]
    (peer,) = [p for p in config["plans"] if p["model"] == "latent-denoiser"]
    (npu,) = [p for p in config["plans"] if p["compute"][0].startswith("npu:")]
    host = "cpu:0"
    config["devices"][gpu["compute"][0]] = 800
    config["devices"][host] = 930
    gpu["resident_mib"][host] = 900
    req = {
        "id": "control",
        "plan": peer["id"],
        "task": "sample-latent",
        "input": {"noise": [0.5, -0.25]},
    }
    with (
        serve(folder, config, env, binary=binary) as sock,
        ThreadPoolExecutor(1) as pool,
    ):
        control = call(sock, req)["ok"]
        assert (
            call(
                sock, {"id": "score", "plan": gpu["id"], "task": "score", "input": {}}
            )["ok"]["value"]
            == 256
        )

        def state(plan):
            return call(sock, {"instances": True})["instances"][plan["id"]]

        with held_worker(sock, logs, gpu["id"]):
            pending = pool.submit(call, sock, dict(req, id="replacement"))
            wait_for(lambda: state(gpu), lambda row: row["state"] == "maintenance")
            start = call(sock, {"start_model": npu["id"]})
            assert start["plan"] == npu["id"]
            status = wait_for(
                lambda: (
                    (state(npu)["lifecycle"] or {}).get("prewarm", {}).get("status")
                ),
                lambda s: s in ("waiting_release", "skipped_capacity"),
            )
            assert status == ("skipped_capacity" if old else "waiting_release")
            held = call(sock, {"resources": True})["domains"][host]
            assert held["reserved_mib"] == 900 and not pending.done()
        assert pending.result()["ok"] == control
        if old:
            assert state(npu)["state"] == "unloaded"
            call(sock, {"start_model": npu["id"]})
        wait_for(lambda: state(npu), lambda row: row["state"] == "ready")
        digit, us = classify_sample(sock, npu, sample)
        assert state(gpu)["state"] == "unloaded"
        charged = call(sock, {"resources": True})["domains"][host]["reserved_mib"]
        assert charged == peer["resident_mib"][host] + npu["resident_mib"][host]
        return dict(
            host_budget_mib=930,
            host_reserved_before_receipt_mib=held["reserved_mib"],
            prewarm_before_receipt=status,
            npu_start_requests=2 if old else 1,
            host_reserved_after_inference_mib=charged,
            replacement_matches_control=True,
            npu_class=digit,
            npu_busy_delta_us=us,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "model_python", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    cfg = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                ROOT / "src/products/muxrt/tools/catalog.py",
                ROOT / "tests/fixtures/cuda_queue",
                ROOT / "src/products/muxrt/examples/latent_denoiser",
                args.fixture.resolve(),
                "--python",
                args.model_python.resolve(),
            ]
        )
    )
    sample = args.fixture / "test_data_set_0"
    runs = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if args.baseline:
            runs["before"] = trial(
                folder / "before", cfg, sample, args.baseline.resolve(), True
            )
        runs["after"] = trial(
            folder / "after", cfg, sample, ROOT / "target/release/muxrt", False
        )
    args.output.write_text(json.dumps(runs, indent=2) + "\n")
