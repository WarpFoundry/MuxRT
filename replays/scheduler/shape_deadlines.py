"""Queue long and short calls to the same warm CUDA model at a known safe point."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import tempfile

from replays.runtime.compute_health import wait_for
from tests.harness.package_checkpoints import serve
from replays.scheduler.serial_deadlines import setup, submit
from tests.harness.service import ROOT, call


def replay(folder, config, binary, old):
    folder.mkdir()
    barrier, model = config["plans"]

    def job(name, items):
        return dict(
            id=name,
            plan=model["id"],
            task="sample-latent",
            trace=True,
            input={"noise": [0.5, -0.25], "items": items},
        )

    gate = folder / "gate"
    env = os.environ | {
        "MUXRT_POLICY": "interactive",
        "MUXRT_CACHE": str(folder / "cache"),
    }
    with serve(folder, config, env, binary=binary) as sock, ExitStack() as stack:
        reference = call(sock, job("measure-long", [1]))["ok"]
        # The same entry point does both shapes. The common short calls dominate its stage average.
        for n in range(16):
            assert call(sock, job(f"short-{n}", []))["ok"] == reference
        instances = call(sock, {"instances": True})["instances"]
        tiers = instances[model["id"]]["execution_tiers"]
        barrier_job = job("barrier", [])
        barrier_job["plan"] = barrier["id"]
        barrier_job["input"]["gate"] = str(gate)
        held = submit(stack, sock, barrier_job)
        try:
            wait_for(gate.with_suffix(".entered").exists, bool)
            older = submit(stack, sock, job("older", [1]))
            due = submit(stack, sock, dict(job("due", []), deadline_ms=180))
        finally:
            gate.touch()
        assert json.loads(held.readline())["ok"] == reference
        r_long, r_due = (json.loads(h.readline()) for h in (older, due))
        assert r_long["ok"] == reference
        if old:
            assert r_due.get("error_kind") == "deadline", r_due
        else:
            assert (
                r_due["ok"] == reference
                and r_due["trace"][0]["dispatch_us"] < r_long["trace"][0]["dispatch_us"]
            )
        return dict(
            tiers=tiers,
            timed_outcome=r_due.get("error_kind", "completed"),
            timed_elapsed_ms=r_due["elapsed_ms"],
            timed_first_dispatch_ms=r_due["first_dispatch_ms"],
            older_first_dispatch_ms=r_long["first_dispatch_ms"],
            older_elapsed_ms=r_long["elapsed_ms"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("python", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        config = setup(root, args.python.resolve())
        config["plans"] = config["plans"][:2]
        model = config["plans"][1]
        model["options"].update(duration_ms=12, ms_per_item=300)
        model["execution_tiers"] = [
            dict(
                task="sample-latent",
                width=1,
                id=name,
                lengths={"/items": n},
                floor_mib=16,
            )
            for name, n in (("short", 0), ("long", 1))
        ]
        runs = {}
        if args.baseline:
            runs["before"] = replay(
                root / "before", config, args.baseline.resolve(), True
            )
        runs["after"] = replay(
            root / "after", config, ROOT / "target/release/muxrt", False
        )
    args.output.write_text(json.dumps(runs, indent=2) + "\n")
