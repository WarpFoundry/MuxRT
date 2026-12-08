"""Observe deadline risk, queued expiry and safe-point release on a real CUDA package."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from tests.harness.package_checkpoints import serve
from replays.integration.packaged_models import reference
from tests.harness.service import ROOT, call, journal_path

# Hold only the first open before the unchanged GPU forward. Each run calibrates the
# warm open cost through the public service, using the same task and model revision.
BARRIER = """
import time
from pathlib import Path
class Held(Sampler):
    def open(self, task, data):
        if marker := data.get("marker"):
            Path(marker).touch()
        time.sleep(data.get("hold_ms", 0) / 1000)
        return super().open(task, data)

def load_model(context):
    return Held(read_weights(context["root"] / "weights.bin"))
"""


def wait_for(read, accept):
    until = time.monotonic() + 5
    while True:
        value = read()
        if accept(value):
            return value
        assert time.monotonic() < until, value
        time.sleep(0.002)


def replay(root, catalog, binary, current):
    root.mkdir()
    log = root / "log"
    env = dict(os.environ, MUXRT_CACHE=str(root / "cache"), MUXRT_LOG_DIR=str(log))
    job = dict(task="sample-latent", trace=True, input={"noise": [0.5, -0.25]})
    marker = root / "entered"
    guided = dict(job, task="guided-latent")
    with serve(root, catalog, env, binary=binary) as sock:
        warm = call(sock, dict(job, id="warm"))
        assert "ok" in warm, warm
        # This returns at a real input boundary after the first CUDA update.
        calibrated = call(
            sock, dict(guided, id="calibrate", input=dict(job["input"], hold_ms=480))
        )
        assert calibrated.get("await_input"), calibrated
        call(sock, {"cancel": "calibrate"})
        snapshot = lambda: call(sock, {"resources": True})
        wait_for(
            snapshot,
            lambda v: not any(o.get("request") == "calibrate" for o in v["owners"]),
        )
        with ThreadPoolExecutor(2) as clients:
            running = clients.submit(
                call,
                sock,
                dict(
                    guided,
                    id="running",
                    deadline_ms=240,
                    input=dict(job["input"], hold_ms=480, marker=str(marker)),
                ),
            )
            wait_for(marker.exists, bool)
            queued = clients.submit(call, sock, dict(job, id="queued", deadline_ms=100))
            if current:
                early = wait_for(snapshot, lambda v: len(v["deadlines"]) == 2)
                early = {r["request"]: r for r in early["deadlines"]}
                for ident, state in [("queued", "queued"), ("running", "in_flight")]:
                    assert (
                        early[ident]["status"] == "at_risk"
                        and early[ident]["state"] == state
                    ), early
            else:
                early = snapshot().get("deadlines")
            waiting = queued.result(timeout=3)
            assert waiting.get("error_kind") == "deadline" and not running.done(), (
                waiting
            )
            if current:
                after = wait_for(
                    snapshot,
                    lambda v: any(r["status"] == "expired" for r in v["deadlines"]),
                )
                assert any(o.get("request") == "running" for o in after["owners"])
            active = running.result(timeout=3)
            assert active.get("error_kind") == "deadline", active
        last = snapshot()
        assert not any(o["kind"] == "session" for o in last["owners"])
        recovered = call(sock, dict(job, id="recovered"))
        assert recovered["ok"] == warm["ok"]
        rows = [
            [v / 8 for v in row] for row in [(2, -1, 1, 0, 3, -3), (-2, 3, 0, 1, 1, 2)]
        ]
        expected = reference(rows, job["input"]["noise"])
        error = max(
            abs(a - b) for a, b in zip(expected, recovered["ok"]["latent"], strict=True)
        )
        assert error < 1e-6
        if current:
            assert not last["deadlines"]
            assert (
                waiting["release_state"] == "queued"
                and waiting["first_dispatch_ms"] is None
            )
            assert waiting["trace"] == [] and waiting["work_ms"] == 0
            assert active["release_state"] == "bound" and active["work_ms"] >= 480
            assert [row["phase"] for row in active["trace"]] == [
                "denoise",
                "cancel",
            ], active
            assert all(
                row["elapsed_ms"] >= row["deadline_ms"] for row in (active, waiting)
            )

        def logs():
            records = [
                json.loads(line)
                for line in journal_path(log).read_text().splitlines()
            ]
            return {
                r["fields"]["request_id"]: r["fields"]
                for r in records
                if r["event"] == "request_result"
                and r["fields"]["status"] == "deadline"
            }

        events = wait_for(logs, lambda v: len(v) == 2)
        if current:
            lines = [
                json.loads(line)
                for line in journal_path(log).read_text().splitlines()
            ]
            warnings = [line for line in lines if line["event"] == "deadline_at_risk"]
            assert sorted(line["fields"]["request"] for line in warnings) == [
                "queued",
                "running",
            ]
            assert all(line["fields"]["remaining_ms"] > 0 for line in warnings)
            for row in (active, waiting):
                record = events[row["id"]]
                for key in (
                    "elapsed_ms",
                    "work_ms",
                    "deadline_ms",
                    "overdue_ms",
                    "release_state",
                ):
                    assert record[key] == row[key], (row, record)
        return dict(
            early=early,
            warnings=[line["fields"] for line in warnings] if current else [],
            terminal_events=events,
            recovered_max_abs_error=error,
            active_phases=[r["phase"] for r in active.get("trace", [])],
            session_owners_after_release=sum(
                o["kind"] == "session" for o in last["owners"]
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("python", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        model = root / "model"
        shutil.copytree(ROOT / "src/products/muxrt/examples/latent_denoiser", model)
        with (model / "muxrt_model.py").open("a") as dst:
            dst.write(BARRIER)
        catalog = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    ROOT / "src/products/muxrt/tools/catalog.py",
                    model,
                    "--gpu-only",
                    "--python",
                    args.python.resolve(),
                ]
            )
        )
        result = dict(compute=catalog["plans"][0]["compute"], controlled_open_ms=480)
        if args.baseline:
            result["baseline"] = replay(
                root / "baseline", catalog, args.baseline.resolve(), False
            )
        result["current"] = replay(
            root / "current", catalog, ROOT / "target/release/muxrt", True
        )
        args.output.write_text(json.dumps(result, indent=2) + "\n")
