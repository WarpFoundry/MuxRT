"""A timed GPU request waits for another model's new resident backing to be sampled."""

import argparse
import copy
import json
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tests.scheduler.device_headroom import catalog, set_control, wait_domain
from tests.runtime.package_checkpoints import job, serve
from tests.integration.service import ROOT, call

GATED_MODEL = """
import time
from pathlib import Path

class Gated(Sampler):
    def open(self, task, data):
        if "gate" in data:
            gate = Path(data["gate"])
            gate.with_suffix(".entered").touch()
            until = time.monotonic() + 8
            while not gate.exists():
                if time.monotonic() >= until:
                    raise TimeoutError("test gate did not open")
                time.sleep(0.002)
        return super().open(task, data)

def load_model(context):
    return Gated(read_weights(context["root"] / "weights.bin"))
"""


def replay(root, cfg, engine, next_mib, expect_success):
    target, holder = cfg["plans"]
    (device,) = target["compute"]
    sample = root / "sample.json"
    gate = root / "gate"
    gate.unlink(missing_ok=True)
    entered = gate.with_suffix(".entered")
    entered.unlink(missing_ok=True)

    def reading(mib):
        set_control(sample, json.dumps({device: mib}))

    reading(cfg["devices"][device])
    request = job("main") | {"plan": target["id"], "task": "sample-latent"}
    peer = job("held") | {"plan": holder["id"]}
    peer["input"]["gate"] = str(gate)
    with serve(
        root, cfg, os.environ | {"MUXRT_CACHE": str(root / "cache")}, binary=engine
    ) as sock:
        reference = call(sock, request)["ok"]
        reading(400)
        wait_domain(sock, device, lambda row: row["grantable_mib"] == 400)
        with ThreadPoolExecutor(1) as client:
            opening = client.submit(call, sock, peer)
            try:
                until = time.monotonic() + 8
                while not entered.exists():
                    assert time.monotonic() < until
                    time.sleep(0.005)
                wait_domain(sock, device, lambda row: row["probe_age_ms"] < 75)
                reading(next_mib)
            finally:
                gate.touch()
            assert opening.result(timeout=5)["partial"] == {"completed_noise_steps": 1}
        snapshot = call(sock, {"resources": True})["domains"][device]
        assert (
            snapshot["observed_free_mib"] == 400 and snapshot["grantable_mib"] < 33
        ), snapshot
        timed = call(sock, request | {"id": "timed", "deadline_ms": 250})
        assert (timed.get("ok") == reference) == expect_success, timed
        if not expect_success:
            assert (
                timed["error_kind"] == "deadline" and timed["first_dispatch_ms"] is None
            )
        reading(cfg["devices"][device])
        held = call(
            sock,
            {
                "append_input": "held",
                "chunk": {"sequence": 0, "end": True, "data": {"offset": [0, 0]}},
            },
        )
        assert held["ok"] == reference
        assert call(sock, request | {"id": "recovered"})["ok"] == reference
        owners = call(sock, {"resources": True})["owners"]
        assert all(row["kind"] == "resident" for row in owners)
        return {
            "last_raw_mib": 400,
            "next_raw_mib": next_mib,
            "grantable_before_mib": snapshot["grantable_mib"],
            "request_mib": 33,
            "deadline_ms": 250,
            "completed": expect_success,
            "elapsed_ms": timed["elapsed_ms"],
            "first_dispatch_ms": timed["first_dispatch_ms"],
            "held_output_matches": True,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("python", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--baseline-engine", type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model = root / "model"
        shutil.copytree(ROOT / "products/muxrt/examples/latent_denoiser", model)
        with (model / "muxrt_model.py").open("a") as f:
            f.write(GATED_MODEL)
        cfg = catalog(model, "--python", args.python.resolve(), "--gpu-only")
        (target,) = cfg["plans"]
        holder = copy.deepcopy(target)
        holder["id"] += "-held"
        cfg["plans"].append(holder)
        target.pop("step_batch")
        target.pop("batch_work_mib")
        cfg["memory_probes"]["cuda"]["command"] = {
            "program": "/bin/cat",
            "args": [str(root / "sample.json")],
        }
        results = {}
        if args.baseline_engine:
            results["before"] = replay(
                root, cfg, args.baseline_engine.resolve(), 400, False
            )
        results["after"] = replay(root, cfg, ROOT / "target/release/muxrt", 400, True)
        results["shortage"] = replay(root, cfg, ROOT / "target/release/muxrt", 25, False)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
