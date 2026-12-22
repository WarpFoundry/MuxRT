"""Compare a separately rebuilt full-forward control with frozen incremental answers."""
import gzip
import json
import hashlib
from pathlib import Path


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def verify(root, name):
    source = root.parent/"sdpa-suite"/name
    quality = read(source/"vllm-answers.json.gz")
    labels = (source if name == "smol" else root.parents[1]/"agent-mix/channel")/"labels.json.gz"
    files = [labels]+[source/f"{engine}-{kind}.json.gz" for engine in ("vllm","sglang") for kind in ("answers","perf")]
    control = read(root/f"{name}.json.gz")
    native = read(root/f"{name}.full.json.gz")
    identity = quality["identities"]["onnx"]
    if (control["inputs_sha256"] != [hashlib.sha256(gzip.decompress(f.read_bytes())).hexdigest() for f in files]
            or control["control"]["attention"] != "sdpa" or native["panel"] != quality["panel_sha256"]
            or control["capture"]["sources"] != quality["sources"] or native["sources"] != quality["sources"]
            or native["worker"] != identity["worker_sha256"]
            or any(native["audit"][k] != identity[k] for k in
                   ("weights_sha256", "checkpoint_sha256", "config_sha256", "verified_parameters"))):
        raise ValueError("unrelated full-forward control")
    stages = {k: v["ids"] for k, v in control["capture"]["stages"].items()}
    stages["native"] = [x["top_scores"][0][0] for x in native["rows"]]
    stages["incremental"] = quality["answers"]["onnx"]
    if stages["incremental"] != quality["answers"]["pt2"]:
        raise ValueError("frontend divergence")
    sequence = ["sdpa", "padded", "pt2", "native", "incremental"]
    print(name, [sum(x != y for x, y in zip(stages[a], stages[b], strict=True))
                 for a, b in zip(sequence, sequence[1:])])
    for row in control["choices"]:
        if row["lost"]:
            print(row["id"], row["gold"], [stages[k][row["index"]] for k in sequence])


if __name__ == "__main__":
    for model in ("smol", "qwen"):
        verify(Path(__file__).resolve().parent, model)
