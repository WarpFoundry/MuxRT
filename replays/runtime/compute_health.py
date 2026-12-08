"""Replay queue-local health transitions with a real GPU/NPU denoiser package."""

import argparse
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from tests.harness.package_checkpoints import serve
from replays.integration.packaged_models import reference
from tests.harness.service import ROOT, call


def wait_for(read, predicate, *, timeout=8):
    until = time.monotonic() + timeout
    while True:
        value = read()
        if predicate(value):
            return value
        assert time.monotonic() < until, value
        time.sleep(0.025)


def trial(root, package, python, binary, old):
    cat = json.loads(
        subprocess.check_output(
            [sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", package, "--python", python]
        )
    )
    plans = {p["compute"][0].split(":")[0]: p for p in cat["plans"]}
    gpu, npu = plans["cuda"], plans["npu"]
    g, n = gpu["compute"][0], npu["compute"][0]
    assert gpu["options"]["revision"] == npu["options"]["revision"]
    probe = cat["compute_probes"]["intel-npu"]
    assert probe["queues"] == [n]
    original = probe["command"]
    mode = root / "mode"
    mode.write_text("healthy" if old else "starting")
    # Only substitute the indicated provider's report. Healthy samples still
    # execute the installed backend discovery command, including the native NPU probe.
    wrapper = root / "probe.py"
    wrapper.write_text("""import json, os, sys
from pathlib import Path
import time
mode, npu, gpu, command = sys.argv[1:5]
state = Path(mode).read_text()
while state == 'starting':
    time.sleep(.01)
    state = Path(mode).read_text()
if state == 'unreadable':
    sys.exit(7)
if state == 'offline':
    print(json.dumps({npu:{'ready':False,'reason':'test queue offline'}, gpu:{'ready':False}}))
else:
    cmd = json.loads(command)
    os.execvpe(cmd['program'], [cmd['program'], *cmd['args']], os.environ)
""")
    probe["command"] = dict(
        program=sys.executable,
        args=[str(wrapper), str(mode), n, g, json.dumps(original)],
        env=original.get("env", {}),
    )
    env = dict(os.environ, MUXRT_CACHE=str(root / "cache"))
    job = dict(
        id="auto",
        task="sample-latent",
        model=npu["model"],
        trace=True,
        input={"noise": [0.5, -0.25]},
    )
    expected = reference(
        [[v / 8 for v in row] for row in [(2, -1, 1, 0, 3, -3), (-2, 3, 0, 1, 1, 2)]],
        job["input"]["noise"],
    )

    def checked(result, plan):
        assert result.get("plan") == plan["id"], result
        error = max(
            abs(a - b) for a, b in zip(result["ok"]["latent"], expected, strict=True)
        )
        assert error < (0.002 if plan is npu else 1e-6)
        return error

    busy = Path("/sys/bus/pci/devices") / n.split(":", 1)[1] / "npu_busy_time_us"
    with serve(root, cat, env, binary=binary) as sock, ThreadPoolExecutor(1) as pool:

        def resources():
            return call(sock, {"resources": True})

        def append(name):
            return call(
                sock,
                dict(
                    append_input=name,
                    chunk=dict(sequence=0, end=True, data={"offset": [0, 0]}),
                ),
            )

        def guided(name, plan):
            return call(sock, dict(job, id=name, plan=plan["id"], task="guided-latent"))

        if not old:
            assert resources()["compute_devices"][n]["probe_state"] == "pending"
            timeout = call(sock, dict(job, plan=npu["id"], deadline_ms=90))
            assert (
                timeout.get("error_kind") == "deadline"
                and timeout["first_dispatch_ms"] is None
            ), timeout
            assert all(row["plan"] != npu["id"] for row in resources()["owners"])
            mode.write_text("healthy")
            wait_for(resources, lambda row: row["compute_devices"][n]["ready"])
        checked(call(sock, dict(job, plan=npu["id"])), npu)
        if old:
            mode.write_text("offline")
            time.sleep(1.4)
            row = resources()["compute_devices"][n]
            assert row["ready"]
            checked(call(sock, dict(job, id="pinned", plan=npu["id"])), npu)
            return dict(
                reported_ready_after_provider_switched_offline=True, pinned_ran=True
            )
        assert guided("preserve", npu)["next_sequence"] == 0
        assert guided("cancel", npu)["next_sequence"] == 0
        assert guided("survivor", gpu)["next_sequence"] == 0
        mode.write_text("unreadable")

        def queues():
            return resources()["compute_devices"]

        def observe(ready):
            row = wait_for(queues, lambda rows: rows[n]["ready"] is ready)
            assert row[g]["ready"]
            return row[n]

        uncertain = observe(False)
        assert (
            uncertain["probe_state"] == "unconfirmed"
            and "compute probe" in uncertain["reason"]
        )
        held = pool.submit(append, "preserve")
        try:
            held.result(timeout=0.25)
            raise AssertionError("unobserved queue advanced")
        except TimeoutError:
            pass
        assert call(sock, {"cancel": "cancel"})["cancel_requested"]
        wait_for(
            resources,
            lambda row: all(o.get("request") != "cancel" for o in row["owners"]),
        )
        checked(call(sock, job), gpu)
        mode.write_text("healthy")
        observe(True)
        checked(held.result(timeout=5), npu)
        assert guided("lost", npu)["next_sequence"] == 0
        mode.write_text("offline")
        assert observe(False)["reason"] == "test queue offline"
        wait_for(
            resources,
            lambda row: all(owner["plan"] != npu["id"] for owner in row["owners"]),
        )
        assert (
            call(sock, {"instances": True})["instances"][npu["id"]]["recovery"] is None
        )
        lost = append("lost")
        assert (
            lost.get("error_kind") == "worker_failure"
            and "test queue offline" in lost["error"]
        ), lost
        pinned = call(sock, dict(job, id="denied", plan=npu["id"]))
        assert "test queue offline" in pinned["error"], pinned
        assert npu["id"] not in call(sock, {"models": True})["plans"]
        auto_error = checked(call(sock, dict(job, id="fallback")), gpu)
        checked(append("survivor"), gpu)
        mode.write_text("healthy")
        observe(True)
        before = int(busy.read_text())
        output = call(sock, dict(job, id="recovered", plan=npu["id"]))
        recovery_error = checked(output, npu)
        busy_delta = int(busy.read_text()) - before
        assert busy_delta > 0
        return dict(
            gpu=g,
            npu=n,
            shared_memory_domain="cpu:0",
            held_before_initial_sample=True,
            cancelled_during_probe_error=True,
            probe_failure_stream_resumed=True,
            fallback_gpu_max_abs_error=auto_error,
            healthy_gpu_stream_completed=True,
            offline_npu_receipt=lost["error"],
            recovered_npu_max_abs_error=recovery_error,
            recovered_npu_busy_us=busy_delta,
            foreign_queue_report_ignored=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "python", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--baseline", type=Path)
    a = cli.parse_args()
    data = {}
    for name, binary in ([("before", a.baseline.resolve())] if a.baseline else []) + [
        ("after", ROOT / "target/release/muxrt")
    ]:
        with tempfile.TemporaryDirectory() as tmp:
            data[name] = trial(
                Path(tmp),
                a.package.resolve(),
                a.python.resolve(),
                binary,
                name == "before",
            )
    a.output.write_text(json.dumps(data, indent=2) + "\n")
