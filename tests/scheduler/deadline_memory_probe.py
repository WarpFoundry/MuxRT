"""Measure deadline admission after physical reclamation and a fresh device reading."""

import argparse
import copy
import json
import os
import tempfile
from pathlib import Path

from tests.scheduler.device_headroom import set_control, wait_domain
from tests.runtime.package_checkpoints import job, serve
from tests.scheduler.reclaim_donors import packages
from tests.integration.service import ROOT, call


def replay(folder, catalog, engine, rebound, expect_success):
    cfg = copy.deepcopy(catalog)
    donor, _, target = cfg["plans"]
    (domain,) = target["compute"]
    cfg["plans"] = [donor, target]
    target.pop("step_batch")
    target.pop("batch_work_mib")
    control = folder / "reading"
    cfg["memory_probes"]["cuda"]["command"] = {
        "program": "/bin/cat",
        "args": [str(control)],
    }

    def report(mib):
        set_control(control, json.dumps({domain: mib}))

    report(cfg["devices"][domain])
    request = job("denoise") | {"task": "sample-latent"}
    lookup = {
        "id": "lookup",
        "plan": donor["id"],
        "task": "score-path",
        "trace": True,
        "input": {"indices": [124083, 874, 524287, 301, 247]},
    }
    with serve(
        folder, cfg, os.environ | {"MUXRT_CACHE": str(folder / "cache")}, binary=engine
    ) as sock:
        expected = call(sock, request)["ok"]
        assert call(sock, lookup)["ok"] == {"score": -2}
        reserve = call(sock, {"resources": True})["domains"][domain].get("device_reserve_mib", 0)
        report(reserve + 31)
        low = wait_domain(
            sock,
            domain,
            lambda row: row["grantable_mib"] == 31 and row["probe_age_ms"] < 100,
        )
        # The next physical sample includes the driver reserve above the desired grantable MiB.
        next_raw = reserve + (33 if rebound else 31)
        report(next_raw)
        timed = call(sock, request | {"id": "timed", "deadline_ms": 250})
        assert (timed.get("ok") == expected) == expect_success, timed
        if not expect_success:
            assert (
                timed["error_kind"] == "deadline" and timed["first_dispatch_ms"] is None
            )
        lifecycle = call(sock, {"instances": True})["instances"][donor["id"]][
            "lifecycle"
        ]
        trimmed = lifecycle["last_memory_trim"]
        assert (
            trimmed["confirmed_mib"] == 2
            and trimmed["report"]["allocator_returned_bytes"] >= 2 << 20
        )
        owners = call(sock, {"resources": True})["owners"]
        assert not any(o.get("request") for o in owners)
        report(cfg["devices"][domain])
        assert call(sock, request | {"id": "recovered"})["ok"] == expected
        assert call(sock, lookup | {"id": "again"})["ok"] == {"score": -2}
        return {
            "raw_mib_before": low["observed_free_mib"],
            "next_raw_mib": next_raw,
            "device_reserve_mib": reserve,
            "required_mib": 33,
            "allocator_returned_bytes": trimmed["report"]["allocator_returned_bytes"],
            "deadline_ms": 250,
            "completed": expect_success,
            "elapsed_ms": timed["elapsed_ms"],
            "first_dispatch_ms": timed["first_dispatch_ms"],
            "work_ms": timed["work_ms"],
            "recovered_outputs_equal": True,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("python", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline-engine", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg = packages(root, str(args.python.resolve()))
        results = {}
        if args.baseline_engine:
            results["periodic"] = replay(
                root, cfg, args.baseline_engine.resolve(), True, False
            )
        for name, rebound in (("recovered", True), ("still_low", False)):
            results[name] = replay(
                root, cfg, ROOT / "target/release/muxrt", rebound, rebound
            )
    args.output.write_text(json.dumps(results, indent=2) + "\n")
