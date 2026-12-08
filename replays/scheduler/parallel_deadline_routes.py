"""Replay an older flexible DDIM request and a GPU-pinned deadline on two warm devices."""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from tests.harness.package_checkpoints import serve
from replays.integration.packaged_models import reference
from tests.harness.service import ROOT, call

WRAPPER = """
import time
from pathlib import Path

load_sampler = load_model

def load_model(context):
    if context["plan"]["id"] == "arrival-barrier":
        def gate(task, data):
            marker = Path(data["marker"])
            marker.with_suffix(".entered").touch()
            until = time.monotonic() + 10
            while not marker.exists():
                if time.monotonic() >= until:
                    raise TimeoutError("arrival gate")
                time.sleep(0.002)
            return True
        return gate
    sampler = load_sampler(context)
    def predict(task, data):
        time.sleep(context["plan"]["options"]["delay_ms"] / 1000)
        state = sampler.open(task, data)
        try:
            while True:
                row = sampler.step(state)
                if "output" in row:
                    return row["output"]
        finally:
            if hasattr(state, "close"):
                state.close()
    if hasattr(sampler, "bind_stages"):
        predict.bind_stages = sampler.bind_stages
    def fixed_warmup(plan):
        return predict("sample-latent", {"noise": [0.5, -0.25]})
    predict.fixed_warmup = fixed_warmup
    return predict
"""


def replay(directory, cfg, binary, gpu, npu, expected, parallel):
    directory.mkdir()
    env = dict(
        os.environ, MUXRT_POLICY="interactive", MUXRT_CACHE=str(directory / "cache")
    )
    marker = directory / "release"
    template = {
        "model": gpu["model"],
        "task": "sample-latent",
        "trace": True,
        "input": {"noise": [0.5, -0.25]},
    }
    busy = (
        Path("/sys/bus/pci/devices")
        / npu["compute"][0].split(":", 1)[1]
        / "npu_busy_time_us"
    )
    with serve(directory, cfg, env, binary=binary) as sock, ExitStack() as stack:

        def submit(job):
            conn = stack.enter_context(socket.socket(socket.AF_UNIX))
            conn.settimeout(15)
            conn.connect(str(sock))
            conn.sendall((json.dumps({"submit": job}) + "\n").encode())
            replies = stack.enter_context(conn.makefile())
            ack = json.loads(replies.readline())
            assert ack.get("accepted"), ack
            return replies

        for plan in (gpu, npu):
            warm = call(sock, dict(template, id="warm-" + plan["id"], plan=plan["id"]))
            assert "ok" in warm, warm
            measure = call(
                sock, dict(template, id="measure-" + plan["id"], plan=plan["id"])
            )
            assert "ok" in measure, measure
        def reservations():
            return {row["plan"]: row["reserved_mib"] for row in call(sock, {"resources": True})["owners"]
                    if row["kind"] == "resident" and row["plan"] in (gpu["id"], npu["id"])}

        grants = reservations()
        instances = call(sock, {"instances": True})["instances"]
        bindings = {}
        fixed_receipts = {}
        for plan in (gpu, npu):
            report = instances[plan["id"]]["load_report"]
            if plan.get("fixed_memory"):
                fixed = report["fixed_memory"]
                assert fixed["reserved_mib"] == grants[plan["id"]]
                fixed_receipts[plan["compute"][0]] = fixed
            if "stage_composition" in plan:
                selected = {stage: {slot: row["provider"] for slot, row in slots.items()}
                            for stage, slots in plan["stage_composition"]["stages"].items()}
                assert report["stage_bindings"] == selected
                bindings[plan["compute"][0]] = selected
        gate = submit(
            dict(
                template,
                id="hold",
                model="barrier",
                plan="arrival-barrier",
                input={"marker": str(marker)},
            )
        )
        until = time.monotonic() + 10
        try:
            while not marker.with_suffix(".entered").exists():
                assert time.monotonic() < until, "barrier did not open"
                time.sleep(0.002)
            older = submit(dict(template, id="older"))
            urgent = submit(
                dict(template, id="urgent", plan=gpu["id"], deadline_ms=1000)
            )
            before = int(busy.read_text())
        finally:
            marker.touch()
        assert json.loads(gate.readline())["ok"]
        turns = []
        for handle in (older, urgent):
            reply = json.loads(handle.readline())
            assert "ok" in reply, reply
            (row,) = reply["trace"]
            output = reply["ok"]
            error = max(
                abs(a - b) for a, b in zip(output["latent"], expected, strict=True)
            )
            assert error < (0.002 if output["device"].startswith("npu:") else 1e-6), (
                reply
            )
            turns.append(
                {
                    "id": reply["id"],
                    "compute": row["compute"],
                    "max_abs_error": error,
                    "dispatch_us": row["dispatch_us"],
                    "finish_us": row["finish_us"],
                    "elapsed_ms": reply["elapsed_ms"],
                }
            )
        delta = int(busy.read_text()) - before
        assert turns[0]["compute"] == (npu if parallel else gpu)["compute"], turns
        assert turns[1]["compute"] == gpu["compute"] and turns[1]["elapsed_ms"] <= 1000, turns
        overlap = max(
            0, min(t["finish_us"] for t in turns) - max(t["dispatch_us"] for t in turns)
        )
        assert (overlap > 0) == parallel and (not parallel or delta > 0), turns
        assert reservations() == grants and len(grants) == 2
        return {"turns": turns, "overlap_us": overlap, "npu_busy_delta_us": delta,
                "resident_grants_mib": grants, "stage_bindings": bindings, "fixed_receipts": fixed_receipts}


def main(args):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        package = root / "package"
        shutil.copytree(args.package, package)
        entry = next(path for path in (package / "muxrt_model.py", package / "edge_model.py") if path.is_file())
        with entry.open("a") as f:
            f.write(WRAPPER)
        cfg = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    ROOT / "src/products/muxrt/tools/catalog.py",
                    package,
                    "--legacy-elastic",
                    "--python",
                    args.python,
                ]
            )
        )
        plans = {p["compute"][0].split(":")[0]: p for p in cfg["plans"]}
        gpu, npu = plans["cuda"], plans["npu"]
        for p, delay in ((gpu, 100), (npu, 130)):
            p.pop("step_batch", None)
            p.pop("batch_work_mib", None)
            p["options"]["delay_ms"] = delay
            p["step_ms"] = delay
        # Hold both scheduler queues in one dispatch so both arrivals are visible together.
        barrier = dict(gpu, model="barrier", id="arrival-barrier", compute=gpu["compute"] + npu["compute"])
        barrier.pop("stage_composition", None)
        cfg["plans"].append(barrier)
        if args.fixed:
            for plan in (gpu, npu):
                plan.update(max_sessions=1, fixed_memory={"outside_pool_mib": 192})
        weights = [
            [v / 8 for v in r] for r in [(2, -1, 1, 0, 3, -3), (-2, 3, 0, 1, 1, 2)]
        ]
        expected = reference(weights, [0.5, -0.25])
        result = {
            "reference": expected,
            "worker_delay_ms": {"cuda": 100, "npu": 130},
            "deadline_ms": 1000,
            "fixed": args.fixed,
        }
        for label, binary in [
            ("before", args.baseline),
            ("after", args.engine),
        ]:
            if binary:
                result[label] = replay(
                    root / label,
                    cfg,
                    binary.resolve(),
                    gpu,
                    npu,
                    expected,
                    label == "after",
                )
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("package", "python", "output", "--baseline"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--engine", type=Path, default=ROOT / "target/release/muxrt")
    cli.add_argument("--fixed", action="store_true", help="reserve each model plan's declared peak at startup")
    main(cli.parse_args())
