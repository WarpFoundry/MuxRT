"""Audit matched final-only services without using either engine's internal clocks."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
from random import Random

from tokenizers import Tokenizer

from check_staggered import score
from staggered_panel import four_panel, identity, quality_rows, schedule_digest


def read(root, name):
    path = root / (name + ".json")
    if path.exists():
        return json.loads(path.read_text())
    return json.loads(gzip.decompress(path.with_suffix(".json.gz").read_bytes()))


def measure(panel, trials):
    costs, output = [], []
    changes = 0
    for case, trial in zip(panel, trials, strict=True):
        if len(case) != 4 or any(count != 64 for _, count in case):
            raise ValueError("unexpected workload")
        short, long = trial["1"], trial["64"]
        if not 0 < short["ns"] < long["ns"]:
            raise ValueError("invalid wall times")
        for (_, n), single, full in zip(case, short["tokens"], long["tokens"], strict=True):
            if len(single) != 1 or len(full) != n:
                raise ValueError("incomplete output")
            changes += single != full[:1]
            output.append(full)
        costs.append((short["ns"], long["ns"] - short["ns"], long["ns"]))
    counts = (sum(len(ids) for case in panel for ids, _ in case), len(output)*63, len(output)*64)
    rates = [n*1e9/sum(times) for n, times in zip(counts, zip(*costs), strict=True)]
    return rates, costs, output, changes


def intervals(stock, native):
    # Use the same sampled bursts for both engines. This quantifies variation
    # across prompts in this run only, not drift between hardware runs.
    random = Random(42)
    pairs = list(zip(stock, native, strict=True))
    samples = []
    for _ in range(4000):
        a, b = zip(*random.choices(pairs, k=len(pairs)))
        samples.append([100*(sum(x)/sum(y)-1) for x, y in zip(zip(*a), zip(*b))])
    return [(sorted(s)[100], sorted(s)[3899]) for s in zip(*samples)]


def verify(run, expected, engine, mode):
    if run["engine"] != engine or any(run[k] != v for k, v in expected.items()):
        raise ValueError("engine, checkpoint, hardware or workload mismatch")
    if engine == "muxrt":
        if (run["sessions"], run["context"]) != (4, 1024):
            raise ValueError("invalid native capacity")
        if mode == "bf16" and run["bf16_reduction"] != "full":
            raise ValueError("expected full BF16 reduction")
    else:
        cfg = run["runtime"]
        settings = dict(dtype="torch.bfloat16", head_dtype="torch.bfloat16", kv_dtype="torch.bfloat16",
                        max_len=1024, kv_bytes=576*1024*1024, block_size=16, blocks=256,
                        prefix=False, speculative=False, sequences=4, temperature=0, ignore_eos=True,
                        tp=1, pp=1, dp=1, max_tokens=64,
                        quantization=None if mode == "bf16" else "compressed-tensors")
        if any(cfg[k] != v for k, v in settings.items()):
            raise ValueError("vLLM runtime mismatch")
        if mode == "bf16" and cfg["reduction"]["bf16_reduced"] is not False:
            raise ValueError("unexpected vLLM reduction")


def compare(root, model, mode, seed):
    config = json.loads((model / "config.json").read_text())
    quant = config.get("quantization_config")
    if mode == "bf16":
        if quant or config.get("dtype", config.get("torch_dtype")) != "bfloat16":
            raise ValueError("expected unquantized BF16")
    elif (not quant or quant.get("format") != "nvfp4-pack-quantized"
          or quant.get("kv_cache_scheme") or quant.get("sparsity_config")):
        raise ValueError("expected NVFP4 with unquantized KV and no sparsity")
    panel = four_panel(model, seed)
    tasks = quality_rows(model, quality_seed=seed)
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    expected = dict(identity(model), seed=seed, schedule=schedule_digest(panel))
    configs = {}
    passed = True
    for tag in (mode, mode + "-reverse"):
        results = []
        for engine in ("vllm", "muxrt"):
            run = read(root, tag + "-" + engine)
            trials = run.pop("trials")
            verify(run, expected, engine, mode)
            if configs.setdefault(engine, run) != run:
                raise ValueError("configuration changed between orders")
            rates, costs, output, changes = measure(panel, trials)
            grades, _ = score(tokenizer, *tasks, zip(output[::2], output[1::2], strict=True))
            correct = {tasks[j][i]["id"] for j, col in enumerate(grades) for i, ok in enumerate(col) if ok}
            results.append((rates, costs, correct))
            print(tag, engine, [round(v, 2) for v in rates], list(map(sum, grades)),
                  "first token changes", changes)
        (base, stock, required), (actual, native, correct) = results
        gains = [100*(v/b-1) for v, b in zip(actual, base)]
        bounds = intervals(stock, native)
        print("gain %", [round(v, 2) for v in gains],
              "paired 95% intervals", [(round(a, 2), round(b, 2)) for a, b in bounds],
              "lost", sorted(required-correct), "gained", sorted(correct-required))
        passed &= required <= correct and min(gains[:2]) > 0
    return passed


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("mode", choices=["bf16", "nvfp4"])
    parser.add_argument("--seed", type=int, default=408024)
    args = parser.parse_args()
    raise SystemExit(0 if compare(args.root, args.model, args.mode, args.seed) else 1)
