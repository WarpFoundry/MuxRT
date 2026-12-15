"""Verify a packaged worker against fresh vLLM trials on a pinned recipe."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from tokenizers import Tokenizer

from check_grouped_phases import fixture, measure, read
from check_pair_panels import responses
from phase_bench import file_digest_ids
from sequence_panel import prepare

REPO = Path(__file__).resolve().parents[3]
DENSE = REPO / "extensions/dense-cuda"
ANCHORS = REPO / "replays/evidence/agent-mix/grouped-phases"
WORKER = "3d3e1fac9a7f798b2505ee41acb6834722f2a7505da8ccc1c2fbb9134c6079f5"


def check(root, mode, model, choices, flashinfer=False, *, candidate=None):
    recipe = json.loads((DENSE / f"recipes/qwen3-4b-{mode}.json").read_text())["files"]
    reference = read(ANCHORS, mode + "-vllm-group")
    labels = read(ANCHORS.parent / "channel", "labels")
    plain = choices.read_bytes()
    if sha256(plain).hexdigest() != labels["plain"]:
        raise ValueError("expected frozen BF16 choice panel")
    tokenizer_path = model / "tokenizer.json"
    if sha256(tokenizer_path.read_bytes()).hexdigest() != recipe["tokenizer.json"]:
        raise ValueError("recipe tokenizer mismatch")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    profile = DENSE / "qk-norm/plugin.json"
    stops = {tokenizer.token_to_id(s) for s in json.loads(profile.read_text())["stops"]}
    if None in stops:
        raise ValueError("missing stop token")
    native_root, version, worker = candidate or (root, "MuxRT 0.2.0-rc34", WORKER)
    files = read(native_root, mode + "-native-group")["files"]
    weights = {k for k in files if k.endswith(".safetensors")}
    if (not recipe.items() <= files.items()
            or weights != {k for k in recipe if k.endswith(".safetensors")}):
        raise ValueError("unexpected checkpoint")

    def load(engine, name, length):
        folder = root / "flashinfer" if flashinfer else root
        if engine == "native":
            folder = native_root
        run = read(folder, f"{mode}-{engine}-{name}")
        if (run["engine"] != engine or run["files"] != files
                or run["gpu"] != reference["gpu"] or run["concurrency"] != 2):
            raise ValueError("engine, files, GPU or concurrency differ")
        if engine == "native":
            if run["worker"] != worker or run["version"] != version:
                raise ValueError("different package")
        elif (run["runtime"] != dict(reference["runtime"], max_tokens=length)
              or run["version"] != reference["version"] or run["multiprocessing"] is not False):
            raise ValueError("vLLM precision, generation or runtime settings changed")
        return run

    engines = ("vllm", "native")
    timing = {e: load(e, "group", 64) for e in engines}
    result = {}
    prompts = fixture("native")
    for engine, run in timing.items():
        if run["input_sha256"] != file_digest_ids(prompts) or len(run["trials"]) != 3:
            raise ValueError("timing workload changed")
        rates = [measure(t, prompts, timing["vllm"]["trials"][0], engine, run["version"])
                 for t in run["trials"]]
        result[engine] = {k: median(t[k] for t in rates) for k in rates[0]}
    result["change_pct"] = {k: 100*(result["native"][k]/v-1) for k,v in result["vllm"].items()}

    def answer(tokens, item):
        if len(tokens) == 1:
            return tokens[0] == labels["letters"][item["answer"]]
        end = next((i for i,t in enumerate(tokens) if t in stops), len(tokens))
        text = tokenizer.decode(tokens[:end], skip_special_tokens=False)
        return text.strip().replace(", ", ",") == item["answer"]

    for name, panel, length in (("choices", json.loads(plain), 1),
                                ("sequence", prepare(model, profile), 64)):
        panel["tokenizer"] = recipe["tokenizer.json"]
        digest = sha256((json.dumps(panel)+"\n").encode()).hexdigest()
        prompts = [(r["id"], r["tokens"], None) for r in panel["rows"]]
        if file_digest_ids(prompts) != read(ANCHORS.parent / "paired-quality",
                                            f"bf16-vllm-{name}")["input_sha256"]:
            raise ValueError("tokenized requests changed across precisions")
        outputs = {e: responses(load(e, name, length), prompts, digest, length) for e in engines}
        scores = {e: sum(answer(tokens, row) for tokens, row in zip(rows, panel["rows"], strict=True))
                  for e, rows in outputs.items()}
        changed = sum(a != b for a,b in zip(*outputs.values(), strict=True))
        result[name] = dict(total=len(prompts), correct=scores, changed=changed)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=("bf16", "nvfp4"))
    parser.add_argument("model", type=Path)
    parser.add_argument("choices", type=Path)
    parser.add_argument("--require-gains", action="store_true")
    parser.add_argument("--flashinfer", action="store_true",
                        help="compare to the separate vLLM trials with FlashInfer available")
    args = parser.parse_args()
    result = check(args.root, args.mode, args.model, args.choices, args.flashinfer)
    print(json.dumps(result, indent=2))
    if any(result[k]["changed"] for k in ("choices", "sequence")):
        raise SystemExit("paired continuations differ")
    if args.require_gains and any(result["change_pct"][k] <= 0 for k in ("prefill", "decode")):
        raise SystemExit("both stages must improve")
