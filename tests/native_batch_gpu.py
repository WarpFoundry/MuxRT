"""Verify native batches against a dense reference and replay a late-arriving client."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from package_checkpoints import serve
from service import ROOT, call


def project(x):
    return [x[0] - 2 * x[2], 0.5 * x[0] + 3 * x[2]]


def total(readings):
    return [sum(column) for column in zip(*(project(x) for x in readings), strict=True)]


def request(tag, task, x):
    return dict(id=tag, model="packed-projection", task=task, input=x, trace=True)


def run(folder, binary, previous):
    shutil.copytree(ROOT / "examples/native_projection", folder / "model")
    program = folder / "model/bin/project"
    program.parent.mkdir()
    shutil.copyfile(binary, program)

    def discover():
        return json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    ROOT / "tools/catalog.py",
                    folder / "model",
                    "--gpu-only",
                    "--python",
                    "/no/model/python",
                ]
            )
        )

    config = discover()
    (plan,) = config["plans"]
    (device,) = plan["compute"]
    env = dict(os.environ, EDGE_POLICY="round-robin", EDGE_CACHE=str(folder / "cache"))
    path = folder / "catalog.json"
    record = {"revision": plan["options"]["revision"], "device": device, "limits": {}}
    if previous:
        shutil.copyfile(previous, program)
        old = discover()
        path.write_text(json.dumps(old))
        failed = subprocess.run(
            [
                ROOT / "target/release/examples/stream_input",
                path,
                old["plans"][0]["id"],
            ],
            text=True,
            input=json.dumps(request("old", "project", [1, 0, 3, 0])) + "\n",
            capture_output=True,
            env=env,
        )
        assert failed.returncode and "batch width one" in failed.stderr, failed.stderr
        record["baseline_wide_plan_rejected"] = True
        shutil.copyfile(binary, program)
    vectors = [[i + 1, 100, -i, 20] for i in range(8)]
    windows = [[v] * (3 + i % 3) for i, v in enumerate(vectors)]
    singles = [request(f"single-{i}", "project", v) for i, v in enumerate(vectors)]
    steps = [request(f"window-{i}", "project-window", w) for i, w in enumerate(windows)]
    singles[2]["input"] = []
    steps[4]["input"] = [vectors[4], []]
    # Isolate width admission from the independently tested startup peak.
    plan["load_work_mib"] = plan["batch_work_mib"][0]
    for limit in [1, 2, 4]:
        config["devices"][device] = (
            plan["resident_mib"][device] + plan["batch_work_mib"][limit - 1][device]
        )
        path.write_text(json.dumps(config))
        record["limits"][str(limit)] = {}
        for jobs in (singles, steps):
            task = jobs[0]["task"]
            command = [ROOT / "target/release/edge", "run", path]
            raw = subprocess.check_output(
                command,
                text=True,
                input="".join(json.dumps(j) + "\n" for j in jobs),
                env=env,
            )
            replies = {r["id"]: r for r in map(json.loads, raw.splitlines())}
            assert len(replies) == len(jobs)
            turns = defaultdict(list)
            calls = {}
            for i, j in enumerate(jobs):
                r = replies[j["id"]]
                if i == (2 if task == "project" else 4):
                    assert r.get("error") == "input width mismatch", r
                    continue
                expected = (
                    project(j["input"]) if task == "project" else total(j["input"])
                )
                assert r.get("ok") == expected, r
                assert len(r["trace"]) == (1 if task == "project" else len(j["input"]))
                for tick in r["trace"]:
                    width = tick["batch_width"]
                    assert (
                        width <= limit
                        and tick["reserved_work_mib"]
                        == plan["batch_work_mib"][width - 1]
                    ), tick
                    turns[tick["turn"]].append(width)
                    t = tick.get("resources") or {}
                    if width > 1:
                        observed = (tick["turn"], width, t["gemm_rows"])
                        assert calls.setdefault(t["gemm_call"], observed) == observed
            assert (
                max(width for members in turns.values() for width in members) == limit
            )
            # Each valid output from a wide turn names the same cuBLAS invocation.
            assert len({turn for turn, width, valid in calls.values()}) == len(calls)
            for turn, width, valid in calls.values():
                # A rejected window's earlier steps are absent from its final error reply.
                assert len(turns[turn]) <= valid <= width
            if limit > 1 and task == "project":
                assert any(valid < width for _, width, valid in calls.values()), calls
            record["limits"][str(limit)][task] = dict(
                correct=7,
                rejected=1,
                gemm_calls=len(calls),
                dispatches_by_width=dict(
                    Counter(members[0] for members in turns.values())
                ),
            )
    with serve(folder, config, env) as sock, ThreadPoolExecutor(1) as pool:
        assert call(sock, request("warm", "project", vectors[0]))["ok"] == project(
            vectors[0]
        )
        long = [vectors[0]] * 640
        short = [vectors[1]] * 5
        in_flight = pool.submit(call, sock, request("long", "project-window", long))
        until = time.monotonic() + 10
        while not any(
            o.get("request") == "long"
            for o in call(sock, {"resources": True})["owners"]
        ):
            assert not in_flight.done() and time.monotonic() < until
        joined = call(sock, request("short", "project-window", short))
        finished = in_flight.result()
        assert joined["ok"] == total(short) and finished["ok"] == total(long)
        a, b = finished["trace"], joined["trace"]
        long_calls = {
            (t.get("resources") or {}).get("gemm_call")
            for t in a
            if t["batch_width"] > 1
        }
        short_calls = {
            (t.get("resources") or {}).get("gemm_call")
            for t in b
            if t["batch_width"] > 1
        }
        assert (
            short_calls
            and long_calls == short_calls
            and a[0]["turn"] < b[0]["turn"] < b[-1]["turn"] < a[-1]["turn"]
        )
        assert not any(
            o.get("request") for o in call(sock, {"resources": True})["owners"]
        )
        record["live_clients"] = dict(
            long_steps=len(a),
            short_steps=len(b),
            shared_gemm_calls=len(short_calls),
            short_completed_before_long=True,
            request_owners_after=0,
        )
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous-worker", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        report = run(Path(tmp), args.binary, args.previous_worker)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
