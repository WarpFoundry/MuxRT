"""Exercise a timed admission when a memory sample overlaps a warm peer's GPU step."""

import argparse
import json
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from deadline_outcomes import wait_for
from device_headroom import catalog, set_control, wait_domain
from package_checkpoints import job, serve
from service import ROOT, call

GATE = """
from pathlib import Path
import time

open_lookup = PathScore.open

def wait_at_open(self, task, data):
    if "gate" in data:
        gate = Path(data["gate"])
        gate.with_suffix(".entered").touch()
        until = time.monotonic() + 8
        while not gate.exists():
            if time.monotonic() >= until:
                raise TimeoutError("test gate")
            time.sleep(0.002)
    return open_lookup(self, task, data)

PathScore.open = wait_at_open
"""


def replay(root, cfg, engine, recovered, expect_success):
    donor, target = cfg["plans"]
    (device,) = target["compute"]
    marker = root / "gate"
    entered = marker.with_suffix(".entered")
    marker.unlink(missing_ok=True)
    entered.unlink(missing_ok=True)

    def reading(mib):
        set_control(root / "reading", json.dumps({device: mib}))

    request = job("reference") | {"task": "sample-latent", "plan": target["id"]}
    lookup = {
        "id": "lookup",
        "task": "score-path",
        "plan": donor["id"],
        "input": {"indices": [124083]},
    }
    reading(cfg["devices"][device])
    with serve(
        root, cfg, os.environ | {"EDGE_CACHE": str(root / "cache")}, binary=engine
    ) as sock:
        expected = call(sock, request)["ok"]
        expected_score = call(sock, lookup)["ok"]
        reading(34)
        wait_domain(sock, device, lambda row: row["grantable_mib"] == 34)
        with ThreadPoolExecutor(2) as clients:
            running = clients.submit(
                call,
                sock,
                lookup
                | {"id": "held", "input": lookup["input"] | {"gate": str(marker)}},
            )
            try:
                wait_for(entered.exists, bool)
                # Submit shortly before a periodic reading, leaving time for a second sample.
                wait_domain(sock, device, lambda row: 880 <= row["probe_age_ms"] <= 940)
                timed = clients.submit(
                    call, sock, request | {"id": "timed", "deadline_ms": 250}
                )
                wait_for(
                    lambda: call(sock, {"resources": True})["deadlines"],
                    lambda rows: any(row["request"] == "timed" for row in rows),
                )
                overlap = wait_domain(
                    sock, device, lambda row: row["probe_age_ms"] < 80
                )
                snap = call(sock, {"resources": True})
                pool = next(
                    o["resident_pool_bytes"][device]
                    for o in snap["owners"]
                    if o["kind"] == "resident" and o["plan"] == donor["id"]
                )
                assert pool["allocated"] == 2 << 20 and pool["sampled_allocated"] == 0
                assert overlap["observed_free_mib"] == 34 and not timed.done()
                reading(34 if recovered else 31)
            finally:
                marker.touch()
            assert running.result()["ok"] == expected_score
            result = timed.result()
        assert (result.get("ok") == expected) == expect_success, result
        if not expect_success:
            assert (
                result["error_kind"] == "deadline"
                and result["first_dispatch_ms"] is None
            )
        reading(cfg["devices"][device])
        assert call(sock, request | {"id": "recovered"})["ok"] == expected
        assert all(
            o["kind"] == "resident" for o in call(sock, {"resources": True})["owners"]
        )
        return {
            "observed_mib": 34,
            "next_mib": 34 if recovered else 31,
            "required_mib": 33,
            "overlapping_sample_credit_bytes": pool["sampled_allocated"],
            "backing_bytes": pool["allocated"],
            "deadline_ms": 250,
            "completed": expect_success,
            "elapsed_ms": result["elapsed_ms"],
            "first_dispatch_ms": result["first_dispatch_ms"],
            "outputs_verified": True,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("python", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline-engine", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        donor = root / "lookup"
        shutil.copytree(ROOT / "tests/models/packed_lookup", donor)
        (donor / "table.bin").write_bytes(bytes(range(256)) * 512)
        with (donor / "edge_model.py").open("a") as f:
            f.write(GATE)
        cfg = catalog(
            donor,
            ROOT / "examples/latent_denoiser",
            "--gpu-only",
            "--python",
            args.python.resolve(),
        )
        target = cfg["plans"][1]
        target.pop("step_batch")
        target.pop("batch_work_mib")
        cfg["memory_probes"]["cuda"]["command"] = {
            "program": "/bin/cat",
            "args": [str(root / "reading")],
        }
        result = {}
        if args.baseline_engine:
            result["baseline"] = replay(
                root, cfg, args.baseline_engine.resolve(), True, False
            )
        for name, recovered in (("after", True), ("insufficient", False)):
            result[name] = replay(
                root, cfg, ROOT / "target/release/edge", recovered, recovered
            )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
