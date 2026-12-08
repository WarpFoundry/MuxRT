"""Exercise startup admission and package-defined graph preparation on a real CUDA worker."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from tests.integration.gpu_instance_isolation import wait_for_state
from tests.runtime.package_checkpoints import serve
from tests.integration.service import ROOT, call


def replay(python, previous=None, previous_engine=None):
    target = dict(
        resident_mib={"$device": 512, "cpu:0": 512},
        load_work_mib={"$device": 64},
        session_mib={},
        work_mib={"$device": 4},
    )
    profiles = [
        dict(target, profile=name, warmup={"width": width})
        for name, width in [("single", 3), ("stepped", 3), ("invalid", 4)]
    ]
    spec = dict(
        abi=1,
        model="external-projection",
        entrypoint="projection:build",
        tasks=["project"],
        files=["projection.py", "weights.json"],
        targets={"cuda": profiles},
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copyfile(
            ROOT / "tests/fixtures/warmup/projection.py", root / "projection.py"
        )
        weights = [[1, -2, 3], [2, 0.5, -1]]
        (root / "weights.json").write_text(json.dumps(weights))
        (root / "muxrt_model.json").write_text(json.dumps(spec))
        env = dict(os.environ, MUXRT_CACHE=str(root / "cache"))

        def catalog(tree):
            return json.loads(
                subprocess.check_output(
                    [
                        sys.executable,
                        next(p for p in (tree / "products/muxrt/tools/catalog.py", tree / "tools/catalog.py") if p.is_file()),
                        root,
                        "--gpu-only",
                        "--python",
                        python,
                    ]
                )
            )

        def request(plan, values):
            return dict(id="projection", task="project", plan=plan["id"], input=values)

        result = {}
        if previous:
            # The historical catalog generator recognizes only the ABI 1 file name.
            (root / "edge_model.json").write_text(json.dumps(spec))
            old = catalog(previous)
            plan = old["plans"][0]
            assert "warmup" not in plan
            with serve(root, old, env) as sock:
                reply = call(sock, request(plan, [1, 2, 3]))
                assert reply.get("error") == "graph was never prepared", reply
                result["baseline_first_request"] = reply["error"]
        config = catalog(ROOT)
        plans = {p["profile"]: p for p in config["plans"]}
        single, stepped, broken = [plans[k] for k in ("single", "stepped", "invalid")]
        (device,) = single["compute"]
        result["device"] = device
        result["revision"] = single["options"]["revision"]
        values = [1, 2, 3]
        inputs = [values, [-2, 4, 1]]
        expected = [
            [sum(w * x for w, x in zip(row, vector)) for row in weights]
            for vector in inputs
        ]

        def cold_pool(sock):
            assert call(sock, request(single, []))["error"] == "input width mismatch"
            (row,) = [
                o
                for o in call(sock, {"resources": True})["owners"]
                if o["kind"] == "resident" and o["plan"] == single["id"]
            ]
            return row["resident_pool_bytes"][device]["allocated"]

        if previous_engine:
            with serve(root, config, env, binary=previous_engine.resolve()) as sock:
                result["baseline_cold_pool_after_rejection"] = cold_pool(sock)
                assert result["baseline_cold_pool_after_rejection"] == 0
                baseline = call(sock, {"instances": True})["instances"][single["id"]]
                assert "warmup_report" not in baseline
                result["baseline_cold_warmup_receipt_available"] = False

        # Prewarm the cooperative plan only, then cold-load the single-forward plan on demand.
        with serve(
            root, dict(config, prewarm=[stepped["id"], broken["id"]]), env
        ) as sock:
            ready = wait_for_state(sock, stepped["id"], lambda r: r["state"] == "ready")
            receipt = ready["lifecycle"]["prewarm"]
            assert receipt["report"]["width"] == 3 and receipt["reserved_work_mib"] == {
                device: 64
            }
            failed = wait_for_state(
                sock,
                broken["id"],
                lambda r: (
                    (r["lifecycle"] or {}).get("prewarm", {}).get("status") == "failed"
                ),
            )
            assert "warmup failed" in failed["lifecycle"]["prewarm"]["error"]
            assert (
                call(sock, {"instances": True})["instances"][single["id"]]["state"]
                == "unloaded"
            )
            allocated = cold_pool(sock)
            # A failed model step may have changed its pool. The historical receipt
            # must stay queryable without being treated as current physical backing.
            assert allocated == 0
            cold_state = call(sock, {"instances": True})["instances"][single["id"]]
            assert cold_state["warmup_report"] == receipt["report"]
            assert cold_state["load_report"]["weight_shape"] == [2, 3]
            result["cold_pool_after_rejected_first_request"] = allocated
            assert receipt["report"]["resident_pool_bytes"][device]["allocated"] == 20
            result["cold_warmup_receipt"] = cold_state["warmup_report"]
            result["prewarm"] = receipt
            result["service"] = {}
            for plan in [single, stepped]:
                pair = [call(sock, request(plan, vector))["ok"] for vector in inputs]
                assert [r["projection"] for r in pair] == expected and [
                    r["replays"] for r in pair
                ] == [1, 2]
                result["service"][plan["profile"]] = pair
                (row,) = [
                    o
                    for o in call(sock, {"resources": True})["owners"]
                    if o["kind"] == "resident" and o["plan"] == plan["id"]
                ]
                assert row["resident_pool_bytes"][device]["allocated"] == 20
            assert all(
                o["kind"] == "resident"
                for o in call(sock, {"resources": True})["owners"]
            )
        for plan in [single, stepped]:
            sdk = json.loads(
                subprocess.check_output(
                    [
                        ROOT / "target/release/examples/stream_input",
                        root / "catalog.json",
                        plan["id"],
                    ],
                    input=json.dumps(request(plan, values)) + "\n",
                    text=True,
                    env=env,
                )
            )
            assert sdk["ok"] == result["service"][plan["profile"]][0]
        tight = dict(
            config,
            devices=dict(config["devices"], **{device: 575}),
            plans=[single],
            prewarm=[single["id"]],
        )
        with serve(root, tight, env) as sock:
            state = wait_for_state(
                sock,
                single["id"],
                lambda r: (
                    (r["lifecycle"] or {}).get("prewarm", {}).get("status")
                    == "skipped_capacity"
                ),
            )
            result["underfunded"] = state["lifecycle"]["prewarm"]
            assert not call(sock, {"resources": True})["owners"]
        return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("python", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--previous", type=Path)
    cli.add_argument("--previous-engine", "--previous-edge", type=Path)
    args = cli.parse_args()
    args.output.write_text(
        json.dumps(
            replay(args.python.resolve(), args.previous, args.previous_engine), indent=2
        )
        + "\n"
    )
