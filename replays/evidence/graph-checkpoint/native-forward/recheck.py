"""Check both full-graph controls against the frozen paired qualification."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

here = Path(__file__).resolve().parent
suite = here.parent/"bounded-prefill"


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


for name in ("smol", "qwen"):
    root = suite/name
    labels = root/"labels.json.gz" if name == "smol" else here.parents[1]/"agent-mix/channel/labels.json.gz"
    refs = [labels] + [root/f"{engine}-{kind}.json.gz" for engine in ("vllm", "sglang")
                       for kind in ("answers", "perf")]
    raw, alternate, incremental, analysis = [
        read(here/f"{name}-{key}.json.gz") for key in ("report", "alt-report", "inc", "analysis")]
    assert analysis["inputs_sha256"] == [sha256(gzip.decompress(path.read_bytes())).hexdigest() for path in refs]
    full = analysis["native_forward"]
    assert full["trace_sha256"] == sha256(gzip.decompress((here/f"{name}-report.json.gz").read_bytes())).hexdigest()
    assert full["worker"] == raw["worker"] == incremental["worker"] != alternate["worker"]
    assert dict(alternate, worker=raw["worker"]) == raw
    scores = [row["top_scores"] for row in raw["rows"]]
    assert scores == incremental["rows"] and len(scores) == 384
    ids = [row[0][0] for row in scores]
    quality = read(refs[1])
    assert quality["sources"] == raw["sources"] == analysis["capture"]["sources"]
    assert quality["panel_sha256"] == raw["panel"] == read(labels)["prefix"]
    assert quality["identities"]["onnx"]["manifest_sha256"] == incremental["manifest"]
    assert ids == full["ids"] == quality["answers"]["onnx"] == quality["answers"]["pt2"]
    stages = analysis["capture"]["stages"]
    assert stages["pt2"]["ids"] == stages["padded"]["ids"]
    changed = sum(x != y for x, y in zip(ids, stages["pt2"]["ids"], strict=True))
    assert changed == stages["pt2"]["engines"]["native_forward"]["different"]
    print(name, "changed winners", changed, "correct native / padded", full["correct"], stages["pt2"]["correct"])
