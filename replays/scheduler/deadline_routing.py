"""Replay the same deadline against a busy warm NPU and an idle cold GPU."""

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
from tests.harness.service import ROOT, call

# Both runs use identical model code. Only the guided request holds the worker
# before its real graph runs, allowing the client to reproduce arrival order.
INSTRUMENTATION = """
import time
from pathlib import Path

class HeldSampler(Sampler):
    def open(self, task, data):
        if task == "guided-latent":
            Path(data["marker"]).touch()
            time.sleep(data["hold_ms"] / 1000)
        return super().open(task, data)

original_load = load_model
def load_model(context):
    return HeldSampler(context) if "provider" in context else original_load(context)
"""


def trial(folder, config, binary, npu, busy, expected):
    marker = folder / "entered"
    job = dict(
        model=npu["model"],
        task="sample-latent",
        trace=True,
        input={"noise": [0.5, -0.25]},
    )
    guided = dict(job, task="guided-latent", plan=npu["id"])
    env = dict(os.environ, MUXRT_POLICY="interactive", MUXRT_CACHE=str(folder / "cache"))
    with serve(folder, config, env, binary=binary) as sock:
        warm = call(sock, dict(job, id="warm", plan=npu["id"]))
        assert "ok" in warm, warm

        def held(ident, ms):
            return call(
                sock,
                dict(
                    guided,
                    id=ident,
                    input=dict(job["input"], marker=str(marker), hold_ms=ms),
                ),
            )

        assert "partial" in held("calibrate", 240)
        marker.unlink()
        with ThreadPoolExecutor(1) as pool:
            blocker = pool.submit(held, "blocker", 120)
            until = time.monotonic() + 5
            while not marker.exists():
                if blocker.done():
                    raise AssertionError(blocker.result())
                assert time.monotonic() < until, "worker did not reach test barrier"
                time.sleep(0.001)
            before = int(busy.read_text())
            start = time.monotonic()
            response = call(sock, dict(job, id="urgent", deadline_ms=450))
            elapsed = (time.monotonic() - start) * 1000
            assert "partial" in blocker.result()
        instances = call(sock, {"instances": True})["instances"]
        gpu = next(p for p in config["plans"] if p["id"] != npu["id"])
        row = dict(
            client_ms=round(elapsed, 2),
            gpu_state=instances[gpu["id"]]["state"],
            busy_delta_us=int(busy.read_text()) - before,
        )
        if "ok" in response:
            assert len(response["trace"]) == 3
            output = response["ok"]
            row.update(
                device=output["device"],
                latent=output["latent"],
                max_abs_error=max(
                    abs(a - b) for a, b in zip(expected, output["latent"], strict=True)
                ),
                wait=response["trace"][0].get("route_wait"),
            )
        else:
            row["error"] = response["error_kind"]
        return row


def replay(args):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        package = folder / "package"
        shutil.copytree(args.package, package)
        with (package / "muxrt_model.py").open("a") as code:
            code.write(INSTRUMENTATION)
        config = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    ROOT / "src/products/muxrt/tools/catalog.py",
                    package,
                    "--python",
                    args.python,
                ]
            )
        )
        plans = {p["compute"][0].split(":")[0]: p for p in config["plans"]}
        npu = plans["npu"]
        plans["cuda"].update(load_ms=2000, step_ms=5)
        npu["step_ms"] = 5
        busy = (
            Path("/sys/bus/pci/devices")
            / npu["compute"][0].split(":", 1)[1]
            / "npu_busy_time_us"
        )
        weights = [
            [v / 8 for v in r] for r in [(2, -1, 1, 0, 3, -3), (-2, 3, 0, 1, 1, 2)]
        ]
        expected = reference(weights, [0.5, -0.25])
        evidence = dict(
            deadline_ms=450,
            calibration_hold_ms=240,
            contention_hold_ms=120,
            cold_gpu_load_hint_ms=2000,
            step_hint_ms=5,
            expected=expected,
        )
        runs = [("deadline_aware", ROOT / "target/release/muxrt")]
        if args.baseline:
            runs.insert(0, ("baseline", args.baseline.resolve()))
        for label, binary in runs:
            path = folder / label
            path.mkdir()
            result = trial(path, config, binary, npu, busy, expected)
            if label == "baseline":
                assert (
                    result.get("error") == "deadline" and result["gpu_state"] == "ready"
                ), result
            else:
                assert (
                    result["device"].startswith("npu:")
                    and result["max_abs_error"] < 0.002
                ), result
                assert (
                    result["wait"]
                    and result["busy_delta_us"] > 0
                    and result["gpu_state"] != "ready"
                ), result
            evidence[label] = result
        return evidence


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ["package", "python", "output", "--baseline"]:
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(replay(args), indent=2) + "\n")
