"""Run from the repository root with PYTHONPATH=."""
import gzip
import json
from pathlib import Path
from replays.benchmarks.graph_submit import digest, summarize

root = Path(__file__).resolve().parent
for model in ("smol", "qwen"):
    data = json.load(gzip.open(root/f"{model}.json.gz"))
    trials = root.parent/"direct-history-suite"/model/"trials.json.gz"
    plan = json.load(gzip.open(trials))["plans"]["combined_contiguous"]
    if (digest(trials) != data["files"]["trials"]
            or data["identity"] != {k: plan[k] for k in ("graph_sha256", "weights_sha256")}):
        raise ValueError("unmatched plan")
    rows = summarize(data["runs"])
    if rows != data["medians"]:
        raise ValueError("summary mismatch")
    for key, values in rows.items():
        print(model, key, *(round(values[k]/1000, 4) for k in ("gpu", "gap", "update", "stop", "read")))
