"""Recompute phase timings and verify shared inputs against the step suite."""
import gzip
import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


for name in ("smol", "qwen"):
    base = root.parent/"step-suite"/name
    original = read(base/"trials.json.gz")["plans"]["combined_graph"]
    answers = read(base/"vllm-answers.json.gz")["answers"]
    data = read(root/f"{name}-timing.json.gz")
    runs = data["runs"]
    control = runs["onnx-native"]
    for kind in ("native", "direct", "unpaired"):
        plan = read(root/f"{name}-{kind}.json.gz")
        expected = original.copy()
        if kind != "native":
            del expected["parallel_linear"]
            expected["scratch_slots"] = plan["scratch_slots"]
            if name == "smol":
                expected["diagnostic_rows"] = 16
        if kind == "direct":
            del expected["decode_graph"]
        assert plan == expected
        audit = json.loads((root/f"{name}-{kind}-audit.json").read_bytes())
        assert audit["weights_sha256"] == control["weights"]
        if kind == "unpaired":
            direct = read(root/f"{name}-direct.json.gz")
            assert plan == dict(direct, decode_graph=True)
            quality = read(root/f"{name}-{kind}-quality.json.gz")
            assert quality["host"] == data["host"]
            assert quality["manifest"] == runs[f"onnx-{kind}"]["manifest"]
            for fmt in ("onnx", "pt2"):
                assert len(answers[fmt]) == 384 and quality["answers"][fmt] == answers[fmt]
        samples = []
        pair = [runs[f"{fmt}-{kind}"] for fmt in ("onnx", "pt2")]
        assert pair[0]["manifest"] == pair[1]["manifest"]
        for row in pair:
            assert row["worker"] == control["worker"] and row["weights"] == control["weights"]
            assert len(row["samples"]) == 24
            for sample, ref in zip(row["samples"], control["samples"], strict=True):
                assert all(sample[k] == ref[k] for k in ("case", "length", "ids"))
                samples.append(sample)
        result = []
        for length in (16, 128, 512):
            group = [s for s in samples if s["length"] == length]
            assert len(group) == 16
            result.append([round(median(s[k] for s in group), 3) for k in ("first_ms", "remaining_ms")])
        print(name, kind, max(row["peak_mib"] for row in pair), result)
