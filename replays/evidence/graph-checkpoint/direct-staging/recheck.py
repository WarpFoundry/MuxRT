"""Compare equivalent trials without treating timing noise as a release result."""
import gzip
import json
from pathlib import Path

root = Path(__file__).resolve().parent


def load(name):
    data = (root/name).read_bytes()
    return json.loads(gzip.decompress(data) if name.endswith(".gz") else data)


for model in ("smol", "qwen"):
    previous, current = (model+"-"+tag for tag in ("previous", "axonmill"))
    old, new = (load(key+"-usage.json") for key in (previous, current))
    if old["final_bytes"] != new["final_bytes"] or old["first"] != new["first"]:
        raise ValueError("different pair size or order")
    for suffix, keys in (("pair", ["sources", "host_sha256"]), ("audit", ["weights_sha256", "checkpoint_sha256"])):
        a, b = (load(f"{key}-{suffix}.json") for key in (previous, current))
        if any(a[k] != b[k] for k in keys):
            raise ValueError("different inputs")
    if load(previous+"-trials.json.gz") != load(current+"-trials.json.gz"):
        raise ValueError("different trial plans")
    for index in (0, 1):
        a, b = (load(f"{key}-run-{index}.json.gz") for key in (previous, current))
        if a["cases"] != b["cases"] or a["artifacts"] != b["artifacts"]:
            raise ValueError("different measurements")
        for x, y in zip(a["runs"], b["runs"], strict=True):
            if any(x[k] != y[k] for k in ("name", "panel", "outputs")):
                raise ValueError("different trial output")
    print(model, old["peak_bytes"], new["peak_bytes"], new["final_bytes"])
