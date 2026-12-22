"""Verify fixed-plan output equivalence against the archived preview."""
import gzip
import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))

workers = {"stock": json.loads((root.parent/"text-suite/suite.json").read_bytes())["setup"]["worker_sha256"]}
imports = read(root/"providers.json.gz")
for name in ("smol", "qwen"):
    runs = read(root/f"{name}-runs.json.gz")
    reference = runs["onnx-stock"]["rows"]
    assert [r["length"] for r in reference] == [16, 128, 512]*10
    assert all(len(r["ids"]) == 16 for r in reference)
    quality = read(root/f"{name}-quality.json.gz")
    assert workers.setdefault("test", quality["worker"]) == quality["worker"] != workers["stock"]
    native = read(root.parent/"text-suite"/name/"vllm-answers.json.gz")["answers"]
    for fmt in ("onnx", "pt2"):
        assert len(quality["answers"][fmt]) == 384 and quality["answers"][fmt] == native[fmt]
        for arm in workers:
            capture = runs[f"{fmt}-{arm}"]
            assert capture["worker"] == workers[arm]
            for a,b in zip(reference, capture["rows"], strict=True):
                assert (a["length"], a["ids"]) == (b["length"], b["ids"])
    for kind in ("original", "combined_graph_bounded_prefill"):
        pair = imports[f"{name}/{kind}"]
        assert pair["onnx"]["ids"] == pair["pt2"]["ids"]
        assert len(pair["onnx"]["ids"]) == 3
        assert pair["onnx"]["files"]["package/weights.bin"] == pair["pt2"]["files"]["package/weights.bin"]
    for length in (16, 128, 512):
        print(name,length,*(round(median(r["remaining_ms"] for fmt in ("onnx","pt2")
             for r in runs[f"{fmt}-{arm}"]["rows"][6:] if r["length"] == length),3) for arm in workers))
print(workers)
