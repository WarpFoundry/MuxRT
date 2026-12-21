"""Recompute the serial and branched CUDA Graph comparison."""
import gzip
import json
from pathlib import Path

from replays.benchmarks.graph_baseline import digest
from replays.benchmarks.graph_decode_burst import compare_branches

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
    for n, row in compare_branches(parallel["runs"], cases).items():
        if row != parallel["gpu_ms"][str(n)]:
            raise ValueError("different branch summary")
        print("branches", name, n, round(row["serial"], 3), round(row["branches"], 3),
              f'{100*(1-1/row["speedup"]):.2f}%')
