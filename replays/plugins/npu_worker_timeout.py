"""Replay a stalled model input pipe and a healthy classifier queued on the same NPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

from tests.harness.intel_npu import tensor
from tests.harness.package_checkpoints import serve
from tests.harness.service import ROOT, call


def trial(root, fixture, binary, baseline):
    catalog = json.loads(
        subprocess.check_output([sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", fixture])
    )
    (classifier,) = catalog["plans"]
    (device,) = classifier["compute"]
    model = ROOT / "tests/fixtures/linear"
    # The fault fixture occupies a scheduling turn but does no NPU arithmetic.
    pid_path = root / "fault.pid"
    read_marker = root / "read"
    catalog["plugins"]["stalled"] = dict(
        program=sys.executable,
        args=[str(ROOT / "tests/fixtures/stalled_reader.py"), str(model / "worker.py")],
    )
    timeout = 400
    catalog["plans"].append(
        dict(
            id="stalled",
            model="stalled",
            plugin="stalled",
            tasks=["embedding"],
            compute=[device],
            resident_mib={"cpu:0": 24},
            work_mib={"cpu:0": 1},
            session_mib={"cpu:0": 1},
            options=dict(
                weights=str(model / "weights.json"),
                worker_timeout_ms=timeout,
                stalled_pid=str(pid_path),
                read_marker=str(read_marker),
                before_read_ms=1600,
                before_reply_ms=0,
            ),
        )
    )
    dataset = fixture / "test_data_set_0"
    job = dict(
        id="control",
        plan=classifier["id"],
        task=classifier["tasks"][0],
        trace=True,
        input=dict(tensors=tensor(dataset / "input_0.pb")),
    )
    ((name, oracle),) = tensor(dataset / "output_0.pb").items()
    large = dict(
        id="fault",
        plan="stalled",
        task="embedding",
        trace=True,
        input=dict(vectors=[[1, 0, 0]], payload="x" * (1 << 20)),
    )
    counter = (
        Path("/sys/bus/pci/devices") / device.split(":", 1)[1] / "npu_busy_time_us"
    )
    with (
        serve(root, catalog, dict(os.environ), binary=binary) as sock,
        ThreadPoolExecutor(1) as pool,
    ):
        first = call(sock, job)
        scores = first["ok"]["tensors"][name]["values"]
        np.testing.assert_allclose(scores, oracle["values"], atol=0.1, rtol=0.02)
        fault = pool.submit(call, sock, large)
        deadline = time.monotonic() + 5
        while not pid_path.exists():
            assert not fault.done() and time.monotonic() < deadline
            time.sleep(0.005)
        owners = call(sock, {"resources": True})["owners"]
        assert any(o["plan"] == "stalled" for o in owners), owners
        start = time.monotonic()
        busy = int(counter.read_text())
        next_row = call(sock, dict(job, id="after"))
        latency = (time.monotonic() - start) * 1000
        busy = int(counter.read_text()) - busy
        assert next_row["ok"] == first["ok"] and busy > 0
        a, b = [r["trace"][0]["resources"] for r in (first, next_row)]
        assert (
            a["worker_pid"] == b["worker_pid"]
            and b["completed_submissions"] == a["completed_submissions"] + 1
        )
        result = fault.result()
        fault_gone = not (Path("/proc") / pid_path.read_text()).exists()
        if baseline:
            assert result["ok"]["vectors"] == [[1, 0]] and read_marker.exists()
        else:
            assert (
                "timed out during open" in result["error"]
                and fault_gone
                and not read_marker.exists()
            )
        owners = call(sock, {"resources": True})["owners"]
        if not baseline:
            assert [(o["plan"], o["kind"]) for o in owners] == [
                (classifier["id"], "resident")
            ], owners
        return dict(
            device=device,
            affected_model_status=result.get("error", "completed"),
            worker_timeout_ms=timeout,
            input_payload_bytes=1 << 20,
            simulated_read_pause_ms=1600,
            queued_classification_ms=round(latency, 2),
            busy_delta_us=busy,
            classifier_worker_reused=True,
            classifier_scores_match=True,
            stalled_worker_reaped=fault_gone,
            remaining_owners=[(o["plan"], o["kind"]) for o in owners],
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fixture", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--baseline", type=Path)
    args = cli.parse_args()
    results = {}
    for label, binary in [
        ("before", args.baseline),
        ("after", ROOT / "target/release/muxrt"),
    ]:
        if binary is not None:
            with tempfile.TemporaryDirectory() as tmp:
                results[label] = trial(
                    Path(tmp),
                    args.fixture.resolve(),
                    binary.resolve(),
                    label == "before",
                )
    args.output.write_text(json.dumps(results, indent=2) + "\n")
