"""Re-evaluate the stored plans with a standalone AxonMill optimizer."""
import gzip
import json
from pathlib import Path
from statistics import median
import subprocess
import sys


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def replay(root, tool):
    policy = json.loads((root / "policy.json").read_bytes())
    baseline = "combined_graph"
    prior = json.loads((root.parents[1] / "composed-suite" / root.name / "build.json").read_bytes())
    protected = prior["selection"]["artifact"]["graph_sha256"]
    paths = [root / f"run-{index}.json.gz" for index in range(2)]
    actual = subprocess.check_output([
        tool, "select-graph-v1", paths[0], "--repeat", paths[1], "--require-top-scores",
        "--decode-first", "--min-speedup", "1", "--max-session-mib", "128", "--protect-graph", protected,
        "--verify-policy", root / "policy.json"])
    assert json.loads(actual) == policy
    trials = read(root / "trials.json.gz")
    plans, events = trials["plans"], trials["event_trials"]
    assert events["parent"] == baseline and events["observed"]
    reserved = baseline + "_reserved"
    assert plans[reserved] == dict(plans[baseline], reserved_session=True)
    expected = {"original", baseline, reserved}
    choices = {key: item["candidate"] for key, item in events["observed"].items()
               if item["candidate"] and item["medians_ms"][item["candidate"]] < .95*item["medians_ms"][0]}
    assert choices == events["choices"]
    if choices:
        dispatch = dict(version=1, multiprocessors=events["multiprocessors"], choices=choices)
        for name, source in (("calibrated", baseline), ("calibrated_" + reserved, reserved)):
            expected.add(name)
            assert plans[name] == dict(plans[source], linear_dispatch=dispatch)
    assert set(plans) == expected
    reports = [read(path) for path in paths]
    for report in reports:
        assert report["artifacts"][baseline]["graph_sha256"] == protected
        assert report["prompt_lengths"] == [16, 128, 512]
        assert set(report["artifacts"]) == set(plans)
    print(root.name, policy["selected"])
    packed = read(root.parents[1] / "graph-prefill" / f"{root.name}-packed.json.gz")
    expected = dict(packed, reserved_session=True)
    if choices:
        expected["linear_dispatch"] = dispatch
    assert read(root / "body.json.gz") == expected
    assert packed == dict(plans[baseline], linear_providers=packed["linear_providers"])
    check_fixed(root, prior, policy)
    for name in plans:
        rows = [row for report in reports for row in report["runs"]
                if row["name"] == name and row["panel"] == "holdout"]
        assert len(rows) == 4
        peak = max(row["peak_bytes"] for row in rows) / 2**20
        medians = [[round(median(value for row in rows for value in row[key][i])/1e6, 3)
                    for i in range(3)] for key in ("first_ns", "next15_ns")]
        print(name, peak, *medians)


def check_fixed(root, prior, policy):
    data = read(root / "timing.json.gz")
    runs = data["runs"]
    quality = read(root / "quality.json.gz")
    audit = json.loads((root / "audit.json").read_bytes())
    answers = read(root.parents[1] / "composed-suite" / root.name / "vllm-answers.json.gz")["answers"]
    artifact = prior["selection"]["artifact"]
    assert quality["host"] == data["host"] == policy["host_sha256"]
    assert audit["weights_sha256"] == artifact["weights_sha256"]
    assert runs["onnx-native"]["manifest"] == policy["artifact"]["manifest_sha256"] == artifact["manifest_sha256"]
    assert runs["onnx-body"]["manifest"] == quality["manifest"]
    for fmt in ("onnx", "pt2"):
        assert quality["answers"][fmt] == answers[fmt] and len(answers[fmt]) == 384
    for kind in ("native", "body"):
        pair = [runs[f"{fmt}-{kind}"] for fmt in ("onnx", "pt2")]
        assert pair[0]["manifest"] == pair[1]["manifest"]
        samples = []
        for row in pair:
            assert row["worker"] == policy["artifact"]["worker_sha256"]
            assert row["weights"] == artifact["weights_sha256"]
            for sample, ref in zip(row["samples"], runs["onnx-native"]["samples"], strict=True):
                assert all(sample[k] == ref[k] for k in ("case", "length", "ids"))
                samples.append(sample)
        result = []
        for length in (16, 128, 512):
            group = [s for s in samples if s["length"] == length]
            assert len(group) == 16
            result.append([round(median(s[k] for s in group), 3) for k in ("first_ms", "remaining_ms")])
        print(kind, max(row["peak_mib"] for row in pair), pair[0]["resident_mib"], result)


if __name__ == "__main__":
    for checkpoint in ("smol", "qwen"):
        replay(Path(__file__).resolve().parent / checkpoint, sys.argv[1])
