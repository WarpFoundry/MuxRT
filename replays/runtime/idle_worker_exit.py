"""Lose a quiet GPU worker with two open streams while another model remains resident."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import select
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time

from tests.harness.package_checkpoints import serve, job, feed
from tests.harness.service import ROOT, call


def trial(root, python, binary, old):
    catalog = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                ROOT / "src/products/muxrt/tools/catalog.py",
                ROOT / "src/products/muxrt/examples/latent_denoiser",
                "--gpu-only",
                # This queue-wakeup scenario requires elastic admission. Fixed grants fail fast.
                "--legacy-elastic",
                "--python",
                python,
            ]
        )
    )
    (base,) = catalog["plans"]
    catalog["plans"] = [
        dict(base, id=p, model=p) for p in ("victim", "healthy", "queued")
    ]
    # Two actual GPU workers fit. Waiting streams hold both grants and the
    # host budget leaves no staging space for parking either group.
    catalog["live_probe"] = False
    catalog["devices"]["cpu:0"] = 2 * base["resident_mib"]["cpu:0"]
    catalog["restart"] = dict(backoff_ms=[100], cooldown_ms=1000)
    logs = root / "logs"
    env = dict(
        os.environ,
        MUXRT_CACHE=str(root / "cache"),
        MUXRT_LOG_DIR=str(logs),
        MUXRT_LOG_LEVEL="debug",
    )

    def events():
        return [
            json.loads(line)
            for path in logs.glob("*.jsonl")
            for line in path.read_text().splitlines()
            if line.endswith("}")
        ]

    def pid(plan):
        return next(
            row["fields"]["worker_pid"]
            for row in reversed(events())
            if row["event"] == "instance_loaded"
            and row["fields"]["instance"]["plan"] == plan
        )

    with serve(root, catalog, env, binary=binary) as sock, ExitStack() as stack:

        def open_job(name, plan, task="guided-latent"):
            return call(sock, dict(job(name), plan=plan, model=plan, task=task))

        expected = open_job("control", "healthy", "sample-latent")["ok"]
        for name, plan in [
            ("survivor", "healthy"),
            ("interrupted", "victim"),
            ("reuse", "victim"),
        ]:
            assert open_job(name, plan)["next_sequence"] == 0
        healthy, victim = pid("healthy"), pid("victim")
        with socket.socket(socket.AF_UNIX) as client:
            client.connect(str(sock))
            service_pid, _, _ = struct.unpack(
                "3i", client.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
            )

        def kill_worker(worker):
            assert (
                int(
                    Path(f"/proc/{worker}/stat")
                    .read_text()
                    .rsplit(")", 1)[1]
                    .split()[1]
                )
                == service_pid
            )
            os.kill(worker, signal.SIGKILL)

        def wait_reap(worker):
            until = time.monotonic() + 1.5
            while Path(f"/proc/{worker}").exists() and time.monotonic() < until:
                time.sleep(0.01)
            return not Path(f"/proc/{worker}").exists()

        waiting = stack.enter_context(socket.socket(socket.AF_UNIX))
        waiting.settimeout(15)
        waiting.connect(str(sock))
        request = dict(
            job("pending"), model="queued", plan="queued", task="sample-latent"
        )
        waiting.sendall((json.dumps({"submit": request}) + "\n").encode())
        stream = stack.enter_context(waiting.makefile())
        assert json.loads(stream.readline())["accepted"]
        if select.select([waiting], [], [], 0.2)[0]:
            raise AssertionError(f"expected a queued request, received {stream.readline()}")
        assert (
            call(sock, {"instances": True})["instances"]["queued"]["state"]
            == "unloaded"
        )
        kill_worker(victim)
        reaped = wait_reap(victim)
        if not old:
            assert json.loads(stream.readline())["ok"] == expected
        state = call(sock, {"instances": True})["instances"]["victim"]
        owners = {o["plan"] for o in call(sock, {"resources": True})["owners"]}
        if old:
            assert not select.select([waiting], [], [], 0)[0]
            assert not reaped and "victim" in owners and state["state"] == "ready"
            return dict(
                reaped_without_new_commands=False,
                state=state["state"],
                charged=sorted(owners),
                queued_still_waiting=True,
            )
        assert (
            reaped
            and owners == {"healthy", "queued"}
            and state["recovery"]["consecutive_failures"] == 1
        ), (reaped, owners, state)
        lost = feed(sock, "interrupted", 0, [0, 0])
        assert (
            lost["error_kind"] == "worker_failure"
            and lost["plan"] == "victim"
            and "signal" in lost["error"]
        ), lost
        assert "unknown session" in feed(sock, "interrupted", 0, [0, 0])["error"]
        feed(sock, "survivor", 0, [0, 0])
        assert feed(sock, "survivor", 1, [0, 0])["ok"] == expected
        assert pid("healthy") == healthy
        # The other lost ID can be reused without receiving the old generation's receipt.
        time.sleep(0.12)
        assert open_job("reuse", "victim")["next_sequence"] == 0
        feed(sock, "reuse", 0, [0, 0])
        assert feed(sock, "reuse", 1, [0, 0])["ok"] == expected
        restarted = pid("victim")
        assert restarted != victim
        # Both workers are now idle, and no client needs to wake the dispatcher.
        kill_worker(restarted)
        assert wait_reap(restarted)
        assert open_job("final", "healthy", "sample-latent")["ok"] == expected
        until = time.monotonic() + 2
        while True:
            retired = {row["fields"]["worker_pid"]: row["fields"] for row in events()
                       if row["event"] == "worker_reaped"}
            if victim in retired and restarted in retired:
                break
            assert time.monotonic() < until, retired
            time.sleep(0.01)
        for receipt in (retired[victim], retired[restarted]):
            assert receipt["exit_code"] is None and receipt["signal"] == signal.SIGKILL, receipt
        return dict(
            retired_workers=[retired[victim], retired[restarted]],
            reaped_without_new_commands=True,
            charged=sorted(owners),
            first_failure=lost,
            healthy_stream_matches_control=True,
            healthy_process_unchanged=pid("healthy") == healthy,
            id_reuse_matches_control=True,
            idle_without_sessions_reaped=True,
            queued_completed_without_resubmit=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("python", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/muxrt")
    parser.add_argument("--old", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result = trial(
            Path(tmp), args.python.resolve(), args.binary.resolve(), args.old
        )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
