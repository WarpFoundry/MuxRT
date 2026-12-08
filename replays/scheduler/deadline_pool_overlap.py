"""Exercise a timed admission when a memory sample overlaps a warm peer's GPU step."""

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from replays.scheduler.deadline_outcomes import wait_for
from tests.harness.device_headroom import catalog, set_control, wait_domain
from tests.harness.package_checkpoints import job, serve
from tests.harness.service import ROOT, call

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

base_load = load_model
def load_model(context):
    import os
    model = base_load(context)
    if os.environ["TEST_POOL_GENERATION"] == "0":
        read = model.resident_pool_bytes
        def unversioned():
            pools = read()
            for row in pools.values():
                row.pop("allocation_generation", None)
            return pools
        model.resident_pool_bytes = unversioned
    return model
"""


DELAYED_PROBE = """
import sys, time
from pathlib import Path
root = Path(sys.argv[1])
if (root / "slow").exists():
    (root / "probe-entered").touch()
    time.sleep(0.35)
print((root / "reading").read_text())
"""


def replay(
    root,
    cfg,
    engine,
    next_mib,
    expect_success,
    *,
    generation=False,
    overlap_mib=34,
    slow_followup=False,
):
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
    slow = root / "slow"
    slow_entered = root / "probe-entered"
    slow.unlink(missing_ok=True)
    slow_entered.unlink(missing_ok=True)
    reading(cfg["devices"][device])
    with serve(
        root,
        cfg,
        os.environ
        | {
            "MUXRT_CACHE": str(root / "cache"),
            "TEST_POOL_GENERATION": str(int(generation)),
        },
        binary=engine,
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
                reading(overlap_mib)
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
                assert ("allocation_generation" in pool) == generation
                assert overlap["observed_free_mib"] == overlap_mib and not timed.done()
                if slow_followup:
                    slow.touch()
                reading(next_mib)
            finally:
                marker.touch()
            assert running.result()["ok"] == expected_score
            result = timed.result()
        if slow_followup and not generation:
            assert slow_entered.exists()
        slow.unlink(missing_ok=True)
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
            "followup_delay_ms": 350 if slow_followup else 0,
            "observed_mib": overlap_mib,
            "allocation_generation": pool.get("allocation_generation"),
            "next_mib": next_mib,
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
        shutil.copytree(ROOT / "tests/fixtures/packed_lookup", donor)
        (donor / "table.bin").write_bytes(bytes(range(256)) * 512)
        with (donor / "muxrt_model.py").open("a") as f:
            f.write(GATE)
        cfg = catalog(
            donor,
            ROOT / "src/products/muxrt/examples/latent_denoiser",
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
                root, cfg, args.baseline_engine.resolve(), 34, False
            )
        engine = ROOT / "target/release/muxrt"
        result["after"] = replay(root, cfg, engine, 34, True)
        result["insufficient"] = replay(root, cfg, engine, 31, False)
        # Once the overlapping sample returns, subsequent reads report only 31.
        # Only the confirmed 34 MiB reading can admit the 33 MiB request.
        result["stable"] = replay(root, cfg, engine, 31, True, generation=True)
        result["stable_low"] = replay(
            root, cfg, engine, 31, False, generation=True, overlap_mib=31
        )
        cfg["memory_probes"]["cuda"]["command"] = {
            "program": sys.executable,
            "args": ["-c", DELAYED_PROBE, str(root)],
        }
        for name, enabled in (("delayed_legacy", False), ("delayed_stable", True)):
            result[name] = replay(
                root, cfg, engine, 34, enabled, generation=enabled, slow_followup=True
            )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
