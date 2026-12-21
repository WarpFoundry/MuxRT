"""Recompute the one-shot client latency comparison."""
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
    for n, row in client_times(parallel["runs"], cases).items():
        if row != parallel["client_ms"][str(n)]:
            raise ValueError("different branch summary")
        direct = row["direct"]["decode"]
        other = row["streams"]["decode"]
        captured = row["capture"]["decode"]
        print(name, n, round(direct, 3), round(other, 3), round(captured, 3),
              f'{100*(other/direct-1):+.2f}%', f'{captured-direct:+.3f} ms')
