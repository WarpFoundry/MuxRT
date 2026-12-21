"""Compare matched BF16 replay plans and the frozen answers from the external suite."""
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
for name in ("smol", "qwen"):
    pair = json.loads((root / f"{name}-pair.json").read_bytes())
    plan = gzip.decompress((root / f"{name}-plan.json.gz").read_bytes())
    assert hashlib.sha256(plan).hexdigest() == pair["files"]["prefix-plan.json"]
    assert json.loads(plan)["reserved_session"] is True
    report = json.load(gzip.open(root / f"{name}.json.gz"))
    answers = json.load(gzip.open(root / f"{name}-answers.json.gz"))
    archived = json.load(gzip.open(root.parent / "composed-suite" / name / "vllm-answers.json.gz"))
    assert report["host"] == pair["host_sha256"] == answers["host"]
    ids = answers["answers"]["onnx"]
    assert len(ids) == 384 and ids == answers["answers"]["pt2"]
    assert ids == archived["answers"]["onnx"] == archived["answers"]["pt2"]
    runs = report["runs"]
    assert list(runs) == ["onnx-native", "onnx-reserved", "pt2-reserved", "pt2-native"]
    reference = runs["onnx-native"]["samples"]
    for key, run in runs.items():
        assert run["worker"] == pair["files"]["package/worker"]
        assert run["weights"] == pair["files"]["package/weights.bin"]
        if key.endswith("-reserved"):
            assert run["manifest"] == answers["manifest"] == pair["files"]["package/muxrt_model.json"]
            control = runs[key.replace("-reserved", "-native")]
            assert run["resident_mib"] == control["resident_mib"]
            assert run["peak_mib"] < control["peak_mib"]
        for a, b in zip(reference, run["samples"], strict=True):
            assert (a["case"], a["length"], a["ids"]) == (b["case"], b["length"], b["ids"])
    for variant in ("native", "reserved"):
        rows = [runs[f"{fmt}-{variant}"] for fmt in ("onnx", "pt2")]
        print(name, variant, max(r["peak_mib"] for r in rows), end=" ")
        for length in (16, 128, 512):
            samples = [s for r in rows for s in r["samples"] if s["length"] == length]
            assert len(samples) == 16
            print([round(median(s[k] for s in samples), 3) for k in ("first_ms", "remaining_ms")], end=" ")
        print()
