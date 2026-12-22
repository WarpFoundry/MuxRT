"""Recheck outputs and pool paired launch orders for the cache experiment."""
import gzip
import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
hashes = {}


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


for name in ("smol", "qwen"):
    runs = read(root/f"{name}-runs.json.gz")
    control = runs["onnx-stock"]["rows"]
    assert [r["length"] for r in control] == [16, 128, 512]*10
    assert all(len(r["ids"]) == 16 for r in control)
    for fmt in ("onnx", "pt2"):
        for mode in ("stock", "test"):
            data = runs[f"{fmt}-{mode}"]
            assert hashes.setdefault(mode, data["worker"]) == data["worker"]
            for a,b in zip(data["rows"], control, strict=True):
                assert (a["length"],a["ids"]) == (b["length"],b["ids"])
                assert a["first_ms"] > 0 and a["remaining_ms"] > 0
    quality = read(root/f"{name}-quality.json.gz")
    assert quality["worker"] == hashes["test"]
    for engine in ("vllm", "sglang"):
        reference = read(root.parent/"text-suite"/name/f"{engine}-answers.json.gz")
        for fmt in ("onnx", "pt2"):
            assert len(quality["answers"][fmt]) == 384
            assert quality["answers"][fmt] == reference["answers"][fmt]
    for length in (16, 128, 512):
        for field in ("first_ms", "remaining_ms"):
            def timing(mode):
                return median(row[field] for fmt in ("onnx", "pt2")
                              for row in runs[f"{fmt}-{mode}"]["rows"][6:] if row["length"] == length)
            before, after = timing("stock"), timing("test")
            print(name, length, field, round(before,3), round(after,3), round(100*(1-after/before),2))
assert hashes["test"] != hashes["stock"]
print(hashes)

for name in ("smol", "qwen"):
    runs = read(root/"prefill"/f"{name}-runs.json.gz")
    baseline = read(root/f"{name}-runs.json.gz")["onnx-stock"]["rows"]
    for key, record in runs.items():
        expected = hashes["stock"] if key.endswith("-stock") else "f2d8f1015e5fcd61958712cac963750ee4a33b9ac114abbe03d468f6ea3d9471"
        assert record["worker"] == expected
        for a, b in zip(record["rows"], baseline, strict=True):
            assert (a["length"], a["ids"]) == (b["length"], b["ids"])
    for length in (16, 128, 512):
        print("prefill", name, length, *(round(median(
            r["first_ms"] for fmt in ("onnx", "pt2")
            for r in runs[f"{fmt}-{mode}"]["rows"][6:] if r["length"] == length), 3)
            for mode in ("stock", "test")))
