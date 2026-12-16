"""Check the two launch orders and report paired graph-transfer measurements."""
import gzip
import json
from pathlib import Path
from statistics import median
import sys


def read(path):
    if path.exists():
        return json.loads(path.read_bytes())
    return json.loads(gzip.decompress(path.with_suffix(".json.gz").read_bytes()))


def summary(data, speech):
    if speech:
        if data["wer"] != 0 or len(data["turns"]) != 4 or len(data["bounded"]) != 2:
            raise ValueError("speech quality or scheduling check failed")
        return data["answers"], [median(data[k]) / 1e6 for k in ("solo", "pair")]
    outputs = []
    for field, count in [("single", 1), ("trials", 64)]:
        if len(data[field]) != 8:
            raise ValueError("missing bursts")
        for rows in data[field]:
            if len(rows) != 4 or any(len(r["tokens"]) != count or len(r["ns"]) != count for r in rows):
                raise ValueError("incomplete burst")
            outputs.append([r["tokens"] for r in rows])
    first_ms = median(max(r["ns"][-1] for r in g) for g in data["single"]) / 1e6
    ns = sum(max(r["ns"][-1] for r in g) - max(r["ns"][0] for r in g) for g in data["trials"])
    memory = data["gpu_memory"]
    if not memory["active_samples"] or memory["peak_bytes"] > memory["budget_mib"] * 2**20:
        raise ValueError("missing or exceeded memory sample")
    return outputs, [first_ms, 32 * 63 * 1e9 / ns, memory["peak_bytes"] / 2**20]


def check(root):
    for panel in ("speech", "qk-norm", "plain"):
        speech = panel == "speech"
        keys = ["worker", "version", "gpu", "sessions"]
        keys += (["audio", "checkpoint", "gpu_mib"] if speech else
                 ["files", "seed", "schedule", "layout", "plugin", "profile", "native_limit_mib",
                  "bf16_reduction", "context"])
        baseline = None
        for name in ("before1", "after1", "after2", "before2"):
            data = read(root / f"{panel}-{name}.json")
            outputs, metrics = summary(data, speech)
            identity = ([data[k] for k in keys], outputs)
            if baseline is None:
                baseline = identity
            elif identity != baseline:
                raise ValueError(f"changed inputs, configuration or outputs in {panel}-{name}")
            print(panel, name, *(round(v, 3) for v in metrics))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
