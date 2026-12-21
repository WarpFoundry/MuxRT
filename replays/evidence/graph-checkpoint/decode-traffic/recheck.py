"""Relate nominal graph payload per token to measured read-only throughput."""
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
screen = json.loads((root/"screen.json").read_bytes())
suite = json.loads((root.parent/"composed-suite/suite.json").read_bytes())
assert screen["device"] == suite["setup"]["device_sha256"]
assert screen["control"] == suite["setup"]["worker_sha256"]
for name in ("smol", "qwen"):
    record = suite["workloads"][name]
    comparison = screen["checkpoints"][record["checkpoint_sha256"]]
    raw = gzip.decompress((root/f"{name}-manifest.json.gz").read_bytes())
    assert all(hashlib.sha256(raw).hexdigest() == ref["manifest_sha256"]
               for ref in record["references"].values())
    graph = json.loads(raw)["targets"]["cuda"]["worker_options"]["graph"]
    assert graph["dtype"] == "bf16" and graph["prefix"]["decode_graph"]
    nodes = graph["nodes"]
    # Each logical projection consumes a matrix once. Include tied logits
    # but exclude embedding, normalization, rotation and activation tensors.
    weights = sum(2*math.prod(graph["constants"][node["args"][1]]["shape"])
                  for node in nodes if node["op"] == "linear")
    kv = sum(2*nodes[int(arg[1:])]["shape"][1] for node in nodes
             if node["op"] == "causal_gqa" for arg in node["args"][1:])
    ref = json.loads((root/f"{name}-read.json").read_bytes())
    assert weights == ref["bytes"] and len(ref["ms_per_pass"]) == 21
    one_pass = median(ref["ms_per_pass"])
    print(name, "linear bytes", weights, "KV bytes/position", kv,
          "read GB/s", round(weights / one_pass / 1e6, 2))
    for n, times in comparison["lengths"].items():
        decode = times["decode"]
        step = decode["control_ms"]/15
        print(n, "control/candidate ms", round(step*15, 3), round(decode["candidate_ms"], 3),
              "linear GB/s", round(weights/step/1e6, 2),
              "relative to scan", round(one_pass/step, 4),
              "mean KV MiB", round(kv*(int(n)+8)/2**20, 2))
