"""Recompute the step replay client latency comparison."""
import gzip
import json
from pathlib import Path

from replays.benchmarks.graph_baseline import digest
from replays.benchmarks.graph_decode_burst import client_times

root = Path(__file__).resolve().parent
base = root.parent/"direct-history-suite"
suite = json.loads((base/"suite.json").read_bytes())
for name in suite["workloads"]:
    path = base/name/"vllm-perf.json.gz"
    frozen = json.loads(gzip.decompress(path.read_bytes()))
    cases = [(s["case"], range(s["length"]), s["ids"]) for s in frozen["runs"][0]["samples"]]
    parallel = json.loads(gzip.decompress((root/(name+".json.gz")).read_bytes()))
    if (parallel["reference_sha256"] != digest(path)
            or parallel["identity"] != dict(frozen["identity"], worker_sha256=parallel["identity"]["worker_sha256"])):
        raise ValueError("different branch graph")
    for n, row in client_times(parallel["runs"], cases, step=True).items():
        if row != parallel["client_ms"][str(n)]:
            raise ValueError("different branch summary")
        direct = row["direct"]["decode"]
        step = row["step"]["decode"]
        print(name, n, round(direct, 3), round(step, 3), f'{100*(1-step/direct):.2f}%')
    for run in parallel["runs"]:
        if run["mode"] == "step" and any(s["rebuilds"] for s in run["samples"]):
            raise ValueError("unexpected graph rebuild")
