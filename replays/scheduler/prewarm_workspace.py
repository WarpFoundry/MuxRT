"""Start the NPU after an independent CUDA request returns its shared host workspace."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from replays.runtime.compute_health import wait_for
from tests.harness.device_headroom import cap_provider, set_control
from tests.harness.intel_npu import classify_sample
from tests.harness.package_checkpoints import serve
from tests.harness.service import ROOT, call


def replay(root, config, sample, binary, baseline=False, external_pressure=False):
    root.mkdir()
    config = deepcopy(config)
    (gpu,) = [p for p in config["plans"] if p["model"] == "cuda-queue"]
    (npu,) = [p for p in config["plans"] if p["compute"][0].startswith("npu:")]
    host = "cpu:0"
    gpu["work_mib"][host] = 64
    config["devices"][host] = 896
    cap = cap_provider(root, config, host)
    with (
        serve(
            root,
            config,
            os.environ | {"MUXRT_CACHE": str(root / "cache")},
            binary=binary,
        ) as sock,
        ThreadPoolExecutor(1) as pool,
    ):

        def instance():
            return call(sock, {"instances": True})["instances"][npu["id"]]

        def warm_status():
            return (instance()["lifecycle"] or {}).get("prewarm", {}).get("status")

        def start():
            row = call(sock, {"start_model": npu["id"]})
            assert row["plan"] == npu["id"], row

        job = {"plan": gpu["id"], "id": "control", "task": "score", "input": {}}
        assert call(sock, job)["ok"]["value"] == 256
        active = pool.submit(
            call,
            sock,
            dict(job, id="gpu", input={"gate": str(root), "host_staging": True}),
        )
        start_count = 1
        try:
            wait_for(lambda: (root / "active").exists(), bool)
            start()
            status = wait_for(
                warm_status, lambda s: s in ("waiting_workspace", "skipped_capacity")
            )
            assert status == ("skipped_capacity" if baseline else "waiting_workspace")
            during = call(sock, {"resources": True})["domains"][host]
            assert during["reserved_mib"] == 832
            assert instance()["state"] == ("unloaded" if baseline else "pending")
            if external_pressure:
                set_control(cap, "111")
            assert not active.done()
        finally:
            (root / "release").touch()
        result = active.result()["ok"]
        assert result["host_bytes"] == 64 << 20 and result["value"] == 256
        if external_pressure or baseline:
            wait_for(warm_status, lambda s: s == "skipped_capacity")
            after = call(sock, {"resources": True})["domains"][host]
            assert after["reserved_mib"] == 768
            if external_pressure:
                assert after["observed_free_mib"] == 111
            set_control(cap, "unlimited")
            start()
            start_count += 1
        wait_for(instance, lambda row: row["state"] == "ready")
        digit, delta = classify_sample(sock, npu, sample)
        return dict(
            status_during_gpu=status,
            host_budget_mib=896,
            reserved_during_gpu_mib=during["reserved_mib"],
            gpu_workspace_bytes=result["host_bytes"],
            gpu_score=result["value"],
            npu_start_requests=start_count,
            capped_free_mib_before_retry=after["observed_free_mib"]
            if external_pressure
            else None,
            npu_class=digit,
            npu_busy_delta_us=delta,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "model_python", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    cat = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                ROOT / "src/products/muxrt/tools/catalog.py",
                ROOT / "tests/fixtures/cuda_queue",
                args.fixture.resolve(),
                "--python",
                args.model_python.resolve(),
            ]
        )
    )
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        sample = args.fixture / "test_data_set_0"
        runs = {}
        if args.baseline:
            runs["before"] = replay(
                folder / "before", cat, sample, args.baseline.resolve(), baseline=True
            )
        for key, pressure in [("after", False), ("external_pressure", True)]:
            runs[key] = replay(
                folder / key,
                cat,
                sample,
                ROOT / "target/release/muxrt",
                external_pressure=pressure,
            )
    args.output.write_text(json.dumps(runs, indent=2) + "\n")
