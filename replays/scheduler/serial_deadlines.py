"""Hold arrivals at one CUDA safe point and replay two deadlines competing with an older request."""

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
from tests.harness.service import ROOT, call

MODEL = """
make_sampler = load_model

def load_model(context):
    from pathlib import Path
    import time
    sampler = make_sampler(context)
    def predict(task, data):
        if "gate" in data:
            path = Path(data["gate"])
            path.with_suffix(".entered").touch()
            until = time.monotonic() + 8
            while not path.exists():
                if time.monotonic() >= until:
                    raise TimeoutError("arrival gate")
                time.sleep(0.002)
        options = context["plan"]["options"]
        delay = options["duration_ms"] + options.get("ms_per_item", 0) * len(data.get("items", []))
        time.sleep(delay / 1000)
        state = sampler.open(task, data)
        try:
            while True:
                row = sampler.step(state)
                if "output" in row:
                    return row["output"]
        finally:
            state.close()
    return predict
"""


def setup(root, python):
    package = root / "sampler"
    shutil.copytree(ROOT / "src/products/muxrt/examples/latent_denoiser", package)
    with (package / "muxrt_model.py").open("a") as f:
        f.write(MODEL)
    config = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                ROOT / "src/products/muxrt/tools/catalog.py",
                package,
                "--gpu-only",
                "--python",
                python,
            ]
        )
    )
    (base,) = config["plans"]
    plan = {k: v for k, v in base.items() if k not in ("step_batch", "batch_work_mib")}
    config["plans"] = [
        dict(plan, id=name, step_ms=ms, options=dict(plan["options"], duration_ms=ms))
        for name, ms in [("barrier", 1), ("ordinary", 120), ("timed", 120)]
    ]
    return config


def submit(stack, sock, request):
    conn = stack.enter_context(socket.socket(socket.AF_UNIX))
    conn.settimeout(12)
    conn.connect(str(sock))
    conn.sendall((json.dumps({"submit": request}) + "\n").encode())
    replies = stack.enter_context(conn.makefile())
    assert json.loads(replies.readline())["accepted"]
    return replies


def replay(directory, config, binary, current):
    directory.mkdir()
    marker = directory / "gate"
    env = dict(
        os.environ,
        MUXRT_CACHE=str(directory.parent / "cache"),
        MUXRT_POLICY="interactive",
    )

    def job(ident, plan, **kw):
        return dict(
            id=ident,
            plan=plan,
            task="sample-latent",
            trace=True,
            input={"noise": [0.5, -0.25]},
            **kw,
        )

    with serve(directory, config, env, binary=binary) as sock, ExitStack() as stack:
        references = [
            call(sock, job("warm-" + p["id"], p["id"]))["ok"] for p in config["plans"]
        ]
        assert references[1:] == references[:-1]
        gate = job("gate", "barrier")
        gate["input"]["gate"] = str(marker)
        pending_gate = submit(stack, sock, gate)
        until = time.monotonic() + 5
        try:
            while not marker.with_suffix(".entered").exists():
                assert time.monotonic() < until
                time.sleep(0.002)
            handles = [submit(stack, sock, job("older", "ordinary"))]
            handles.extend(
                submit(stack, sock, job(k, "timed", deadline_ms=300))
                for k in ("due1", "due2")
            )
            demand = call(sock, {"resources": True}).get("serial_deadline_queues")
            if current:
                (queue,) = demand
                assert queue["queue"] == config["plans"][0]["compute"][0]
                assert queue["turns_due"] == 2 and queue["cutoff_request"] == "due2", (
                    queue
                )
                assert 0 < queue["slack_ms"] < 120, queue
        finally:
            marker.touch()
        assert json.loads(pending_gate.readline())["ok"] == references[0]
        replies = [json.loads(h.readline()) for h in handles]
        assert replies[0]["ok"] == references[0]
        assert all(
            r.get("ok") == references[0] or r.get("error_kind") == "deadline"
            for r in replies
        )
        met = sum("ok" in r for r in replies[1:])
        assert met == (2 if current else 1), replies
        first = min(
            (r for r in replies if r["trace"]),
            key=lambda r: r["trace"][0]["dispatch_us"],
        )
        assert first["id"] == ("due1" if current else "older"), replies
        return {
            "first": first["id"],
            "serial_deadline_queues": demand,
            "met": met,
            "outcomes": [
                {
                    "id": r["id"],
                    "success": "ok" in r,
                    "first_dispatch_ms": r.get("first_dispatch_ms"),
                    "elapsed_ms": r["elapsed_ms"],
                }
                for r in replies
            ],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("python", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        config = setup(root, args.python.resolve())
        record = {
            "compute": config["plans"][0]["compute"],
            "deadline_ms": 300,
            "added_worker_delay_ms": 120,
        }
        for label, engine in [
            ("before", args.baseline),
            ("after", ROOT / "target/release/muxrt"),
        ]:
            if engine:
                record[label] = replay(
                    root / label, config, engine.resolve(), label == "after"
                )
    args.output.write_text(json.dumps(record, indent=2) + "\n")
