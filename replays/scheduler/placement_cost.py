"""Compare host parking and consolidation for the same live CUDA model and arrival trace."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from tests.harness.package_checkpoints import feed, job, serve, to_second_boundary
from tests.harness.service import ROOT, call

# Introduce a reproducible target-side import cost. The source's host checkpoint
# path and the sampler's actual CUDA forward use the original package implementation.
TARGET_DELAY = """
base_load = load_model
def load_model(context):
    model = base_load(context)
    delay = context["plan"]["options"].get("restore_delay_ms", 0)
    if delay:
        import time
        original = model.read_checkpoint
        def read(task, stream):
            time.sleep(delay / 1000)
            return original(task, stream)
        model.read_checkpoint = read
    return model
"""


def replay(folder, catalog, binary, delay, expected, *, timed=False):
    folder.mkdir()
    source, replica, foreground = catalog["plans"]
    replica["options"] = dict(replica["options"], restore_delay_ms=delay)
    env = dict(os.environ, MUXRT_CACHE=str(folder / "cache"), MUXRT_POLICY="interactive")
    with serve(folder, catalog, env, binary=binary) as sock:

        def owners():
            return call(sock, {"resources": True})["owners"]

        def finish(ident):
            row = feed(sock, ident, 1, [-0.125, 0.25])
            assert "ok" in row, row
            return row

        def urgent(ident, deadline=None):
            request = dict(
                job(ident),
                plan=foreground["id"],
                model=foreground["model"],
                task="sample-latent",
                priority=10,
                deadline_ms=deadline,
            )
            row = call(sock, request)
            assert "ok" in row, row
            return row

        def movable(ident):
            # Fill the replica's last slot during open, then release it for the transfer.
            to_second_boundary(sock, dict(job("slot"), plan=replica["id"]))
            to_second_boundary(sock, job(ident))
            assert any(
                r.get("request") == ident and r["plan"] == source["id"]
                for r in owners()
            )
            assert call(sock, {"cancel": "slot"})["cancel_requested"]
            until = time.monotonic() + 5
            while any(r.get("request") == "slot" for r in owners()):
                assert time.monotonic() < until
                time.sleep(0.002)

        to_second_boundary(sock, dict(job("ref"), plan=source["id"]))
        reference = finish("ref")["ok"]
        to_second_boundary(sock, dict(job("fixed"), plan=replica["id"]))
        to_second_boundary(sock, dict(job("park-training"), plan=source["id"]))
        warm_fg = urgent("calibrate-fg")
        train = finish("park-training")
        assert train["ok"] == reference and any(
            x["phase"] == "restore" for x in train["trace"]
        )
        movable("move-training")
        transfer = call(
            sock,
            {"relocate": "move-training", "target": replica["id"], "staging_mib": 1},
        )
        assert transfer["destination"]["payload_bytes"] == 10
        assert finish("move-training")["ok"] == reference

        movable("mobile")
        # Set a foreground deadline from the previous cold run and its actual park time.
        deadline = int(warm_fg["elapsed_ms"] + 200) if timed else None
        fg = urgent("foreground", deadline)
        assert fg["ok"] == warm_fg["ok"]
        after = [r for r in owners() if r.get("request") == "mobile"]
        assert len(after) == 1, after
        actual = "park" if after[0]["kind"] == "host_checkpoint" else "relocate"
        assert actual == expected, (actual, expected, fg["instance_lifecycle"])
        mobile = finish("mobile")
        fixed = finish("fixed")
        assert mobile["ok"] == fixed["ok"] == reference
        assert not any(
            r["kind"] in ("session", "transfer", "host_checkpoint") for r in owners()
        )
        phases = [r["phase"] for r in mobile["trace"]]
        assert (
            ("park" in phases and "restore" in phases)
            if actual == "park"
            else ("relocate" in phases)
        )
        record = fg["instance_lifecycle"][source["id"]].get("last_placement_choice")
        if binary == ROOT / "target/release/muxrt":
            assert (
                record["selected"] == actual
                and record["waiting_request"] == "foreground"
            )
        if timed:
            assert (
                record["park_release_ms"]
                <= record["release_budget_ms"]
                < record["move_release_ms"]
            )
            assert (
                record["move_release_ms"]
                < record["park_release_ms"] + record["park_resume_ms"]
            )
            assert fg["elapsed_ms"] < deadline
        return dict(
            deadline_ms=deadline,
            replica_restore_delay_ms=delay,
            action=actual,
            forecast=record,
            foreground_elapsed_ms=fg["elapsed_ms"],
            foreground_first_dispatch_ms=fg["first_dispatch_ms"],
            resumed_phases=phases,
            resumed_output=mobile["ok"],
            equals_uninterrupted=True,
        )


def trial(args):
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        package = root / "model"
        shutil.copytree(ROOT / "src/products/muxrt/examples/latent_denoiser", package)
        with (package / "muxrt_model.py").open("a") as stream:
            stream.write(TARGET_DELAY)
        cat = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    ROOT / "src/products/muxrt/tools/catalog.py",
                    package,
                    "--gpu-only",
                    "--python",
                    args.python.resolve(),
                ]
            )
        )
        (source,) = cat["plans"]
        (device,) = source["compute"]
        replica = dict(
            source, id="replica", step_ms=500, max_sessions=2, session_mib={device: 2}
        )
        foreground = dict(source, id="foreground-plan", model="foreground", step_ms=5)
        cat.update(
            plans=[dict(source, step_ms=1), replica, foreground],
            pressure_migration=True,
            devices=cat["devices"] | {device: 850},
        )
        result = dict(compute=device, logical_gpu_mib=850)
        if args.baseline:
            result["previous_slow"] = replay(
                root / "baseline", cat, args.baseline.resolve(), 3500, "relocate"
            )
        for label, delay, expected in [("fast", 0, "relocate"), ("slow", 3500, "park")]:
            result[label] = replay(
                root / label, cat, ROOT / "target/release/muxrt", delay, expected
            )
        result["limited_slack"] = replay(
            root / "timed", cat, ROOT / "target/release/muxrt", 500, "park", timed=True
        )
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("python", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(trial(args), indent=2) + "\n")
