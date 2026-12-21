"""Recompute GPU-only timings and compare with historical client time budgets."""
import gzip
import json
from pathlib import Path

from replays.benchmarks.graph_baseline import digest
from replays.benchmarks.graph_decode_burst import summarize

root = Path(__file__).resolve().parent
base = root.parent/"direct-history-suite"
suite = json.loads((base/"suite.json").read_bytes())
for name, workload in suite["workloads"].items():
    path = base/name/"vllm-perf.json.gz"
    frozen = json.loads(gzip.decompress(path.read_bytes()))
    data = json.loads(gzip.decompress((root/(name+".json.gz")).read_bytes()))
    if (data["reference_sha256"] != digest(path)
            or data["identity"] != dict(frozen["identity"], worker_sha256=data["identity"]["worker_sha256"])):
        raise ValueError("different reference graph")
    cases = [(s["case"], range(s["length"]), s["ids"]) for s in frozen["runs"][0]["samples"]]
    for n, row in summarize(data["runs"], cases).items():
        if row != data["gpu_ms"][str(n)]:
            raise ValueError("different summary")
        target = min(metrics["reference_decode_ms"] for peer in workload["references"].values()
                     for metrics in peer["by_prompt_tokens"][str(n)]["by_order"].values())
        print(name, n, *(round(row[k], 3) for k in ("direct", "first", "warm")),
              round(target, 3), f'{100*(1-target/row["warm"]):.1f}%')
