"""Recheck fixed-plan preview results against the selected step suite plans."""
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
for workload in ("smol", "qwen"):
    trial = json.loads(gzip.decompress((root/f"{workload}.json.gz").read_bytes()))
    archive = root.parent/"step-suite"/workload/"trials.json.gz"
    selected = json.loads(gzip.decompress(archive.read_bytes()))["plans"]["combined_graph"]
    fast, original = trial["fast"], trial["original"]
    assert fast["plan"] == selected and "decode_graph" not in original["plan"]
    assert fast["choice"]["selected"] == "combined_graph"
    a, b = fast["receipt"], original["receipt"]
    for key in ("planner_sha256", "host_sha256"):
        assert a[key] == b[key]
    for key in ("package/worker", "package/weights.bin", "deploy.json"):
        assert a["files"][key] == b["files"][key]
    for label, row in trial.items():
        plan = row["plan"]
        encoded = (json.dumps(plan, indent=2) + "\n").encode()
        assert hashlib.sha256(encoded).hexdigest() == row["receipt"]["files"]["prefix-plan.json"]
        assert row["receipt"]["checked"]["weights_sha256"] == selected["weights_sha256"]
        assert plan["graph_sha256"] == selected["graph_sha256"]
        assert len(row["runs"]) == 2
        samples = []
        for run in row["runs"]:
            assert len(run["samples"]) == 24
            for s, ref in zip(run["samples"], original["runs"][0]["samples"], strict=True):
                assert all(s[k] == ref[k] for k in ("case", "length", "ids"))
                samples.append(s)
        times = [[round(median(s[k] for s in samples if s["length"] == n), 3)
                  for k in ("first_ms", "remaining_ms")] for n in (16, 128, 512)]
        print(workload, label, max(r["peak_mib"] for r in row["runs"]), times)
