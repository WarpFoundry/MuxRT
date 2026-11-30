"""Charge NPU first-step host workspace while a CUDA DDIM session holds the same host domain."""

import argparse
import json
import os
import tempfile
from pathlib import Path

from tests.scheduler.device_headroom import catalog
from tests.runtime.package_checkpoints import job, serve
from tests.integration.packaged_models import reference
from tests.integration.service import ROOT, call


def trial(folder, cfg, gpu, npu, engine, current):
    folder.mkdir()
    env = dict(os.environ, MUXRT_CACHE=str(folder / "cache"))
    request = dict(job("warm"), task="sample-latent", plan=npu["id"])
    busy = (
        Path("/sys/bus/pci/devices")
        / npu["compute"][0].split(":", 1)[1]
        / "npu_busy_time_us"
    )
    weights = [
        [v / 8 for v in row] for row in [(2, -1, 1, 0, 3, -3), (-2, 3, 0, 1, 1, 2)]
    ]
    expected = reference(weights, request["input"]["noise"])
    with serve(folder, cfg, env, binary=engine) as sock:
        control = call(sock, request)["ok"]
        held = call(sock, dict(job("held"), plan=gpu["id"]))
        assert held["partial"] == {"completed_noise_steps": 1}, held
        before = int(busy.read_text())
        result = call(sock, dict(request, id="under-pressure", deadline_ms=500))
        delta = int(busy.read_text()) - before
        if current:
            assert result["ok"] == control, result
            grants = [step["reserved_work_mib"]["cpu:0"] for step in result["trace"]]
            assert grants == [1, 1, 1] and delta > 0, (grants, delta)
            observed = {
                "npu_busy_delta_us": delta,
                "host_grants_mib": grants,
                "max_abs_error": max(
                    abs(a - b)
                    for a, b in zip(result["ok"]["latent"], expected, strict=True)
                ),
            }
            assert observed["max_abs_error"] < 0.002
        else:
            assert result.get("error_kind") == "deadline" and not result.get("trace"), (
                result
            )
            observed = {"npu_busy_delta_us": delta, "result": "expired_before_dispatch"}
        finished = call(
            sock,
            {
                "append_input": "held",
                "chunk": {"sequence": 0, "end": True, "data": {"offset": [0, 0]}},
            },
        )
        assert (
            max(
                abs(a - b)
                for a, b in zip(finished["ok"]["latent"], expected, strict=True)
            )
            < 1e-6
        )
        return observed | {"cuda_output": finished["ok"], "npu_control": control}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("package", "python", "report", "--baseline"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    cfg = catalog(args.package, "--python", args.python)
    plans = {p["compute"][0].split(":")[0]: p for p in cfg["plans"]}
    gpu, npu = plans["cuda"], plans["npu"]
    npu["input_workspace"] = {
        "sample-latent": {
            "array": "/noise",
            "tiers": [{"max_items": 2, "work_mib": {"cpu:0": 1}}],
        }
    }
    cfg["devices"]["cpu:0"] = 898
    cfg["pressure_migration"] = False
    report = {
        "configured_host_limit_mib": 898,
        "deadline_ms": 500,
        "cuda": gpu["compute"],
        "npu": npu["compute"],
    }
    with tempfile.TemporaryDirectory() as tmp:
        for label, binary in (
            ("before", args.baseline),
            ("after", ROOT / "target/release/muxrt"),
        ):
            if binary:
                report[label] = trial(
                    Path(tmp) / label, cfg, gpu, npu, binary.resolve(), label == "after"
                )
    args.report.write_text(json.dumps(report, indent=2) + "\n")
