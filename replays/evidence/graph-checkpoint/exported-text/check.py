"""Check graph-first deployments against the independently audited checkpoint build."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

root = Path(sys.argv[1])
files = ("package/muxrt_model.json", "package/weights.bin", "package/worker", "deploy.json",
         "prefix-plan.json", "text.json", "tokenizer.json")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


results = {}
for name in ("smol", "qwen"):
    checkpoint = root/(name+"-ck")
    baseline = {key: digest(checkpoint/key) for key in files}
    audit = json.loads((checkpoint/"weight-audit.json").read_bytes())
    assert audit["weights_sha256"] == baseline["package/weights.bin"]
    record = results[name] = dict(files=baseline, parameters=audit["verified_parameters"], primary={})
    for fmt, peer in (("pt2", "onnx"), ("onnx", "pt2")):
        bundle = root/(name+"-"+fmt)
        receipt = json.loads((bundle/"sources.json").read_bytes())
        assert receipt["planned_from"] == fmt and receipt["checked"]["format"] == peer
        assert receipt["checked"]["weights_sha256"] == audit["weights_sha256"]
        plan = json.loads((checkpoint/"prefix-plan.json").read_bytes())
        mapping = json.loads((bundle/"mapping.json").read_bytes())
        assert receipt["checked"]["graph_sha256"] == plan["graph_sha256"]
        assert mapping["graph_sha256"] == audit["graph_sha256"]
        assert receipt["sources"] == {k: digest(root/name/("decoder."+k)) for k in (fmt,peer)}
        assert not (bundle/"weight-audit.json").exists() and not (bundle/"exports").exists()
        assert {key: digest(bundle/key) for key in files} == baseline
        cmd = [bundle/"bin/muxrt", "generate"]
        args = [bundle, "The capital of France is", "12"]
        full = subprocess.check_output(cmd+args)
        assert full and full == subprocess.check_output(cmd+["--stream"]+args)
        record["primary"][fmt] = dict(sources=receipt["sources"], checked=receipt["checked"],
                                    completion=full.decode(), planner=receipt["planner_sha256"])
    assert record["primary"]["pt2"]["completion"] == record["primary"]["onnx"]["completion"]
print(json.dumps(results, indent=2))
