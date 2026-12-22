"""Verify paired stop traces and summarize only full 15-step continuations."""
import gzip
import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
workers = {}
for name in ("smol", "qwen"):
    runs = json.loads(gzip.decompress((root/(name+".json.gz")).read_bytes()))["runs"]
    control = runs["onnx-old"]
    assert len(control["sequence"]) == 36
    expected = [i+1 for i, token in enumerate(control["sequence"]) if token not in control["sequence"][:i]]
    assert 3 in expected
    for key, row in runs.items():
        version = key.split("-")[1]
        assert workers.setdefault(version, row["worker"]) == row["worker"]
        assert row["manifest"] == control["manifest"] and row["sequence"] == control["sequence"]
        assert row["positions"] == expected and row["eos"] == control["eos"] and row["eos"]
        for a, b in zip(control["samples"], row["samples"], strict=True):
            assert all(a[k] == b[k] for k in ("length", "mode", "ids"))
        assert len(row["samples"]) == 48
        for stop, fixed in zip(row["samples"][:24], row["samples"][24:], strict=True):
            assert stop["mode"] == "eos" and fixed["mode"] == "fixed"
            assert len(fixed["ids"]) == 16
            ids = fixed["ids"]
            end = next((i+1 for i,x in enumerate(ids) if x in row["eos"]), 16)
            assert stop["ids"] == ids[:end]
    for mode in ("eos", "fixed"):
        for length in (16, 128, 512):
            values = []
            for arm in ("old", "new"):
                samples = [s["next_ms"] for fmt in ("onnx", "pt2") for s in runs[fmt+"-"+arm]["samples"]
                           if s["mode"] == mode and s["length"] == length and len(s["ids"]) == 16]
                values.append(median(samples))
            old, new = values
            print(name, mode, length, len(samples), round(old, 3), round(new, 3), round(100*(1-new/old), 2))
assert workers["old"] != workers["new"]
print(workers)
