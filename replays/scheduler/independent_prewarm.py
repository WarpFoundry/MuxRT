"""Verify manual model starts through the shared service with active GPU work."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from replays.runtime.compute_health import wait_for
from tests.harness.intel_npu import tensor
from tests.harness.package_checkpoints import serve
from tests.harness.service import ROOT, call


def replay(folder, config, sample, binary, baseline):
    folder.mkdir()
    plans = {p["model"]: p for p in config["plans"]}
    active, waiting = (plans[name]["id"] for name in ("cuda-queue", "latent-denoiser"))
    (npu,) = [p for p in plans.values() if p["compute"][0].startswith("npu:")]
    counter = (
        Path("/sys/bus/pci/devices")
        / npu["compute"][0].split(":", 1)[1]
        / "npu_busy_time_us"
    )
    request = {"id": "gpu", "task": "score", "plan": active, "input": {}}
    digit = {
        "task": npu["tasks"][0],
        "id": "image",
        "plan": npu["id"],
        "trace": True,
        "input": {"tensors": tensor(sample / "input_0.pb")},
    }
    ((output_name, expected),) = tensor(sample / "output_0.pb").items()
    with (
        serve(
            folder,
            config,
            os.environ | {"MUXRT_CACHE": str(folder / "cache")},
            binary=binary,
        ) as sock,
        ThreadPoolExecutor(1) as pool,
    ):

        def states():
            return {
                k: v["state"]
                for k, v in call(sock, {"instances": True})["instances"].items()
            }

        assert call(sock, request)["ok"]["value"] == 256
        held = pool.submit(
            call, sock, dict(request, id="held", input={"gate": str(folder)})
        )
        try:
            wait_for(lambda: (folder / "active").exists(), bool)
            for plan in [waiting, npu["id"]]:
                reply = call(sock, {"start_model": plan})
                assert "error" not in reply, reply
                if plan == waiting:
                    # Submit the peer after the older GPU start has fresh samples.
                    # This removes the race between the two providers' replies.
                    acknowledged = time.monotonic()
                    wait_for(
                        lambda: call(sock, {"resources": True})["domains"],
                        lambda domains: all(
                            domains[d].get("probe_state") == "ready"
                            and domains[d]["probe_age_ms"] + 3
                            < (time.monotonic() - acknowledged) * 1000
                            for d in plans["latent-denoiser"]["resident_mib"]
                        ),
                    )
            start = time.monotonic()
            if baseline:
                until = start + 3
                while time.monotonic() < until:
                    snapshot = states()
                    assert snapshot[npu["id"]] == "pending", (
                        snapshot,
                        call(sock, {"instances": True}),
                    )
                    time.sleep(0.025)
            else:
                wait_for(states, lambda rows: rows[npu["id"]] == "ready")
            observed_ms = (time.monotonic() - start) * 1000
            during = states()
            assert during[active] == "busy" and during[waiting] == "pending"
            before = int(counter.read_text())
            if not baseline:
                row = call(sock, digit)
            assert not held.done()
        finally:
            (folder / "release").touch()
        completed = held.result()["ok"]
        assert completed["value"] == 256 and completed["submissions"] > 1
        wait_for(
            states, lambda rows: all(s == "ready" for s in rows.values()), timeout=20
        )
        if baseline:
            row = call(sock, digit)
        delta = int(counter.read_text()) - before
        output = row["ok"]["tensors"][output_name]
        values, oracle = output["values"], expected["values"]
        assert output["shape"] == expected["shape"] and len(values) == len(oracle)
        assert all(abs(a - b) <= 0.1 + 0.02 * abs(b) for a, b in zip(values, oracle))
        assert values.index(max(values)) == oracle.index(max(oracle))
        assert row["trace"][0]["resources"]["completed_submissions"] >= 1 and delta > 0
        return {
            "states_before_gpu_release": during,
            "observation_ms": round(observed_ms, 1),
            "npu_classified_before_gpu_release": not baseline,
            "npu_busy_delta_us": delta,
            "npu_class": values.index(max(values)),
            "npu_max_absolute_error": max(abs(a - b) for a, b in zip(values, oracle)),
            "gpu_score": completed["value"],
            "gpu_iterations": completed["submissions"],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fixture", "model_python", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--baseline", type=Path, help="binary built from 9a34251")
    args = parser.parse_args()
    config = json.loads(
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
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        results = {}
        if args.baseline:
            results["before"] = replay(
                folder / "before", config, sample, args.baseline.resolve(), True
            )
        results["after"] = replay(
            folder / "after", config, sample, ROOT / "target/release/muxrt", False
        )
    args.output.write_text(json.dumps(results, indent=2) + "\n")
