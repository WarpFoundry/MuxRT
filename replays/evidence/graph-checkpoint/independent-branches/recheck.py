"""Replay plan selection from both imports, without CUDA or model weights."""
import gzip
import json
from pathlib import Path
from statistics import median
import subprocess
import sys


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def check(root, tool):
    sources = json.loads((root / "sources.json").read_bytes())
    policy = json.loads((root / "policy.json").read_bytes())
    paths = [root / f"run-{i}.json.gz" for i in range(2)]
    result = subprocess.check_output([
        tool, "select-graph-v1", paths[0], "--repeat", paths[1], "--require-top-scores",
        "--decode-first", "--min-speedup", "1", "--max-session-mib", "128",
        "--verify-policy", root / "policy.json"])
    assert json.loads(result) == policy
    assert policy["selected"] == sources["tuning"]["selected"]
    assert policy["artifact"]["graph_sha256"] == sources["tuning"]["graph_sha256"]
    assert policy["artifact"]["worker_sha256"] == sources["files"]["package/worker"]
    assert policy["artifact"]["weights_sha256"] == sources["checked"]["weights_sha256"]
    plans = read(root / "trials.json.gz")["plans"]
    reports = list(map(read, paths))
    print(root.name, len(plans), policy["selected"])
    branches = [name for name in plans if "_independent" in name]
    assert branches
    for report in reports:
        assert set(plans) == set(report["artifacts"])
        assert report["generated"] == 16 and report["repeats"] == 7
    for name in branches:
        parent = name.replace("_independent", "")
        assert plans[parent]["parallel_linear"] and "parallel_linear" not in plans[name]
        assert plans[name]["decode_graph"]
        for report in reports:
            assert report["top_scores"][name] == report["top_scores"][parent]
            for panel in ("screen", "holdout"):
                responses = [r["outputs"] for r in report["runs"]
                             if r["name"] in (name, parent) and r["panel"] == panel]
                assert len(responses) == 4 and all(x == responses[0] for x in responses)
        def latency(key):
            rows = [row for report in reports for row in report["runs"]
                    if row["name"] == key and row["panel"] == "holdout"]
            return [round(median(t for row in rows for t in row["next15_ns"][i])/1e6, 3)
                    for i in range(3)]
        print(parent, latency(parent), latency(name))


if __name__ == "__main__":
    for workload in ("smol", "qwen"):
        check(Path(__file__).resolve().parent / workload, sys.argv[1])
