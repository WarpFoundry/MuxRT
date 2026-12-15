"""Compare Qwen3-4B NVFP4 clients on a shared artifact, panel and token stream."""
import argparse
from hashlib import sha256, file_digest
import json
from math import isfinite
from pathlib import Path
from statistics import median

from check_layer_trace import read, score, fixture
from sequence_panel import prepare
from tokenizers import Tokenizer


def verify(root, model, profile):
    labels = read(Path(__file__).resolve().parents[2]/"evidence/agent-mix/channel", "labels")
    files = {}
    for path in sorted(model.iterdir()):
        if path.suffix in (".json", ".safetensors"):
            with path.open("rb") as stream:
                files[path.name] = file_digest(stream, "sha256").hexdigest()
    config = json.loads((model/"config.json").read_bytes())["quantization_config"]
    if (config["format"] != "nvfp4-pack-quantized" or config["sparsity_config"]
            or config["kv_cache_scheme"] is not None or files["tokenizer.json"] != labels["tokenizer"]):
        raise ValueError("unexpected artifact")
    panel = prepare(model, profile)
    digest = sha256((json.dumps(panel)+"\n").encode()).hexdigest()
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    stops = {tokenizer.token_to_id(s) for s in json.loads(profile.read_text())["stops"]}

    def answer(row):
        tokens = row["tokens"]
        if len(tokens) != 64 or None in stops:
            raise ValueError("invalid answer or stop tokens")
        end = next((i for i,t in enumerate(tokens) if t in stops), len(tokens))
        return tokenizer.decode(tokens[:end], skip_special_tokens=False).strip().replace(", ", ",")

    result, streams, answers, choices = {}, {}, {}, {}
    for engine in ("native", "vllm"):
        timed, quality, seq = [read(root, engine+"-"+key) for key in ("paired","panel","sequence")]
        for data in (timed, quality, seq):
            if (data["engine"] != engine or data["files"] != files or data["version"] != timed["version"]
                    or data.get("worker") != timed.get("worker")
                    or data["panel"] != (digest if data is seq else labels["plain"])):
                raise ValueError("changed artifact, worker or input panel")
        if engine == "vllm":
            runtime = timed["version"]["runtime"]
            expected = dict(dtype="torch.bfloat16", head_dtype="torch.bfloat16", kv_dtype="torch.bfloat16",
                            quantization="compressed-tensors", block_size=16, blocks=128, prefix=False,
                            speculative=False, temperature=0, sequences=2, max_len=1024, tp=1, pp=1, dp=1)
            if not expected.items() <= runtime.items():
                raise ValueError("incompatible vLLM runtime")
        rates = []
        for ones, batch in zip(timed["paired_first"], timed["samples"], strict=True):
            total = first = count = 0
            tokens = []
            for a, b, (key, ids, _) in zip(ones, batch, fixture("native"), strict=True):
                if (a["id"] != key or b["id"] != key or len(b["tokens"]) != 64 or
                        a["token"] != b["tokens"][0] or not isfinite(b["seconds"]) or
                        not 0 < a["seconds"] < b["seconds"]):
                    raise ValueError("invalid paired trial")
                count += len(ids)
                first += a["seconds"]
                total += b["seconds"]
                tokens.append(b["tokens"])
            if streams.setdefault(engine, tokens) != tokens:
                raise ValueError("unstable generation")
            rates.append((count/first, len(batch)*63/(total-first)))
        if len(rates) < 2:
            raise ValueError("need two timed trials")
        choices[engine] = quality["quality"]
        answers[engine] = []
        for row, out in zip(panel["rows"], seq["quality"], strict=True):
            if row["id"] != out["id"]:
                raise ValueError("sequence panel mismatch")
            answers[engine].append(answer(out))
        result[engine] = dict(prefill=median(r[0] for r in rates), decode=median(r[1] for r in rates),
                              choices=score(labels, choices[engine], choices[engine])["correct"],
                              sequences=sum(a == q["answer"] for a,q in zip(answers[engine],panel["rows"])))
    result["changed_choices"] = score(labels, choices["native"], choices["vllm"])["changed_from_bf16"]
    result["changed_answers"] = sum(a != b for a,b in zip(*answers.values(), strict=True))
    result["prefix_lengths"] = [next((i for i in range(64) if x[i] != y[i]), 64)
                                for x,y in zip(*streams.values(), strict=True)]
    result["speedup"] = {k: result["native"][k]/result["vllm"][k]-1 for k in ("prefill","decode")}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root","model","profile"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.root, args.model, args.profile), indent=2))
