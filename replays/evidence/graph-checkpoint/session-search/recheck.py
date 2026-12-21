"""Re-evaluate the stored plans with a standalone AxonMill optimizer."""
import gzip
import json
from pathlib import Path
from statistics import median
import subprocess
import sys


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def replay(root, tool):
    policy = json.loads((root / "policy.json").read_bytes())
    baseline = "combined_graph"
    prior = json.loads((root.parents[1] / "composed-suite" / root.name / "build.json").read_bytes())
    protected = prior["selection"]["artifact"]["graph_sha256"]
    paths = [root / f"run-{index}.json.gz" for index in range(2)]
    actual = subprocess.check_output([
        tool, "select-graph-v1", paths[0], "--repeat", paths[1], "--require-top-scores",
        "--min-speedup", "1", "--max-session-mib", "128", "--protect-graph", protected,
        "--verify-policy", root / "policy.json"])
    assert json.loads(actual) == policy
    plans = read(root / "trials.json.gz")["plans"]
    reports = [read(path) for path in paths]
    for report in reports:
        assert report["artifacts"][baseline]["graph_sha256"] == protected
        assert report["prompt_lengths"] == [16, 128, 512]
        assert set(report["artifacts"]) == set(plans) and len(plans) == 6
    for suffix in ("", "_cublas-prefill-shared"):
        assert plans[baseline + "_reserved" + suffix] == dict(plans[baseline + suffix], reserved_session=True)
    print(root.name, policy["selected"])
    for name in plans:
        rows = [row for report in reports for row in report["runs"]
                if row["name"] == name and row["panel"] == "holdout"]
        assert len(rows) == 4
        peak = max(row["peak_bytes"] for row in rows) / 2**20
        medians = [[round(median(value for row in rows for value in row[key][i])/1e6, 3)
                    for i in range(3)] for key in ("first_ns", "next15_ns")]
        print(name, peak, *medians)


if __name__ == "__main__":
    for checkpoint in ("smol", "qwen"):
        replay(Path(__file__).resolve().parent / checkpoint, sys.argv[1])
