"""Recheck capture comparisons against the paired native controls."""
import gzip
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
for name in ("smol", "qwen"):
    reference = root.parent / "composed-suite" / name
    labels = (reference / "labels.json.gz" if name == "smol" else
              root.parents[1] / "agent-mix/channel/labels.json.gz")
    sources = [labels, *(reference / f"{peer}-{kind}.json.gz"
                         for peer in ("vllm", "sglang") for kind in ("answers", "perf"))]
    hashes = [hashlib.sha256(gzip.decompress(p.read_bytes())).hexdigest() for p in sources]
    original = json.load(gzip.open(sources[1]))
    receipt = (root / f"{name}-pair.json").read_bytes()
    pair = json.loads(receipt)
    before, after, native = [json.load(gzip.open(root / f"{name}-{stage}.json.gz"))
                             for stage in ("before", "after", "native")]
    assert before["inputs_sha256"] == after["inputs_sha256"] == hashes
    assert after["replacement_receipt_sha256"] == hashlib.sha256(receipt).hexdigest()
    assert native["manifest"] == pair["files"]["package/muxrt_model.json"] == original["identities"]["onnx"]["manifest_sha256"]
    assert native["host"] == pair["host_sha256"]
    assert native["answers"]["onnx"] == native["answers"]["pt2"] == original["answers"]["onnx"]
    old, new = before["capture"], after["capture"]
    assert old["sources"] == original["sources"] and new["sources"] == pair["sources"]
    assert old["sources"]["onnx"] == new["sources"]["onnx"] and old["external"] == new["external"]
    for control in ("padded", "eager"):
        assert old["stages"][control] == new["stages"][control]
    for stage, report in (("before", old), ("after", new)):
        ids = report["stages"]["pt2"]["ids"]
        expected = report["stages"]["padded"]["ids"]
        assert len(ids) == len(expected) == len(native["answers"]["onnx"]) == 384
        different = {i for i, (a, b) in enumerate(zip(ids, expected)) if a != b}
        changes = {item["index"] for item in report["score_differences"]}
        assert different <= changes
        print(name, stage, "changed vectors", len(changes), "changed winners", len(different))
    assert not different
