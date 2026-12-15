"""Recompute same-artifact throughput and single-token accuracy from archived runs."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median
import sys

from channel_panel import SUBJECTS
from dual import fixture


def check(root):
    def read(name):
        return json.loads(gzip.decompress((root/(name+".json.gz")).read_bytes()))

    def seconds(row):
        t = row["seconds"]
        if not isfinite(t) or t <= 0:
            raise ValueError("invalid elapsed time")
        return t

    labels = read("labels")
    ids = [r["id"] for r in labels["rows"]]
    if (len(set(ids)) != 384 or set(labels["letters"]) != set("ABCDEFGHIJ")
            or Counter(r["subject"] for r in labels["rows"]) != {s:64 for s in SUBJECTS}):
        raise ValueError("incomplete subject panel")
    prompts = fixture("native")
    summary, predictions, files, refs = {}, {}, {}, {}
    for name in ("bf16", "native", "vllm"):
        plain, prefixed = read(name), read(name+"-prefix")
        files[name] = plain["files"]
        if (files[name] != prefixed["files"] or files[name]["tokenizer.json"] != labels["tokenizer"]
                or plain["model"] != "Qwen3-4B" or prefixed["model"] != plain["model"]):
            raise ValueError("checkpoint mismatch")
        stats = summary[name] = {}
        for style, run in (("plain", plain), ("prefix", prefixed)):
            external = name == "vllm"
            if (run["engine"] != ("vllm" if external else "native")
                    or run["panel"] != labels[style] or [r["id"] for r in run["quality"]] != ids):
                raise ValueError("wrong engine or question panel")
            if external and run["version"] != dict(vllm="0.35.0", kv_mib=288):
                raise ValueError("unexpected vLLM configuration")
            if not external:
                if run["worker"] != prefixed["worker"] or run["version"] != "MuxRT 0.2.0-rc16":
                    raise ValueError("unexpected native version")
            if len(run["samples"]) != (3 if name != "bf16" and style == "plain" else 1):
                raise ValueError("incomplete speed panel")
            speeds, memory = [], []
            for sample in run["samples"]:
                output = []
                for row, (key, _, _) in zip(sample, prompts, strict=True):
                    if row["id"] != key or len(row["tokens"]) != 64 or not row["resident_mib"] > 0:
                        raise ValueError("bad generation")
                    output.append(row["tokens"])
                    memory.append(row["resident_mib"])
                if refs.setdefault(name, output) != output:
                    raise ValueError("unstable output")
                speeds.append(1024/sum(seconds(r) for r in sample))
            if style == "plain":
                stats.update(tokens_s=speeds, median_tokens_s=median(speeds), resident_mib=max(memory))
            else:
                for row, sample in zip(run["first"], run["samples"][0], strict=True):
                    if row["id"] != sample["id"] or row["token"] != sample["tokens"][0]:
                        raise ValueError("first-token mismatch")
                first = mean(seconds(r) for r in run["first"])
                stats.update(first_ms=1000*first, split_full_ms=64000/speeds[0],
                             estimated_next_ms=(64000/speeds[0]-1000*first)/63)
            valid = correct = 0
            predictions[name, style] = []
            for answer, row in zip(labels["rows"], run["quality"], strict=True):
                token = row["token"]
                predictions[name, style].append(token)
                choices = "ABCDEFGHIJ"[:answer["choices"]]
                if answer["answer"] not in choices:
                    raise ValueError("unexpected answer")
                valid += token in [labels["letters"][c] for c in choices]
                correct += token == labels["letters"][answer["answer"]]
            stats[style] = dict(correct=correct, invalid=384-valid, accuracy=correct/384,
                                mean_ms=1000*mean(seconds(r) for r in run["quality"]))
    config = gzip.decompress((root/"config.json.gz").read_bytes())
    q = json.loads(config)["quantization_config"]
    group, = q["config_groups"].values()
    if (sha256(config).hexdigest() != files["native"]["config.json"] or q["format"] != "pack-quantized"
            or q["quant_method"] != "compressed-tensors" or group["targets"] != ["Linear"]
            or group["weights"] != dict(num_bits=8, type="int", symmetric=True, strategy="channel", dynamic=False)
            or any(group.get(k) is not None for k in ("input_activations", "output_activations"))):
        raise ValueError("unexpected W8 configuration")
    if read("native")["worker"] != read("bf16")["worker"]:
        raise ValueError("native plugin mismatch")
    if files["native"] != files["vllm"] or files["native"]["config.json"] == files["bf16"]["config.json"]:
        raise ValueError("expected shared W8 and distinct BF16")
    summary["native_over_vllm"] = summary["native"]["median_tokens_s"]/summary["vllm"]["median_tokens_s"]
    for name in ("bf16", "vllm"):
        summary["native"]["prefix"]["same_as_"+name] = sum(a == b for a, b in zip(
            predictions["native", "prefix"], predictions[name, "prefix"], strict=True))
    return summary


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
