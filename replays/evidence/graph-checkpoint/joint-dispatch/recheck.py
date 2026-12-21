"""Verify both recorded selections and compare continuation IDs across workers."""
import gzip
import json
from pathlib import Path
from statistics import median
import subprocess
import sys


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def check(root, optimizer):
    receipt = json.loads((root/"sources.json").read_bytes())
    policy = json.loads((root/"policy.json").read_bytes())
    paths = [root / f"run-{i}.json.gz" for i in range(2)]
    replay = subprocess.check_output([
        optimizer, "select-graph-v1", paths[0], "--repeat", paths[1], "--require-top-scores",
        "--decode-first", "--min-speedup", "1", "--max-session-mib", "128",
        "--verify-policy", root/"policy.json"])
    assert json.loads(replay) == policy
    assert policy["selected"] == receipt["tuning"]["selected"]
    assert policy["artifact"]["graph_sha256"] == receipt["tuning"]["graph_sha256"]
    assert policy["artifact"]["weights_sha256"] == receipt["checked"]["weights_sha256"]
    trials = load(root/"trials.json.gz")
    plans, events = trials["plans"], trials["event_trials"]
    choices = {}
    for key, row in events["observed"].items():
        times = row["medians_ms"]
        fastest = times.index(min(times))
        if fastest:
            choices[key] = fastest
    assert choices == events["joint"]["choices"]
    assert ("joint" in plans) == bool(choices and choices != events["choices"])
    if "joint" in plans:
        assert plans["joint"]["linear_dispatch"]["choices"] == choices
    reports = list(map(load, paths))
    print(root.name, len(plans), policy["selected"])
    for name in plans:
        rows = [row for report in reports for row in report["runs"]
                if row["name"] == name and row["panel"] == "holdout"]
        assert len(rows) == 4
        print(name, [round(median(ns for row in rows for ns in row["next15_ns"][i])/1e6, 3)
                     for i in range(3)])
    stream = json.loads((root/"stream.json").read_bytes())
    assert stream["old"] == policy["artifact"]["worker_sha256"] != stream["new"]
    assert stream["host"] == policy["host_sha256"]
    assert {(r["format"], r["worker"]) for r in stream["runs"]} == {
        (fmt, arm) for fmt in ("onnx", "pt2") for arm in ("old", "new")}
    for key in ("ids", "segmented"):
        outputs = {tuple(r[key]) for r in stream["runs"]}
        assert len(outputs) == 1 and len(outputs.pop()) == 32


if __name__ == "__main__":
    for name in ("smol", "qwen"):
        check(Path(__file__).resolve().parent/name, sys.argv[1])
