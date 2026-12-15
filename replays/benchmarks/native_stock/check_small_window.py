"""Audit Qwen3-0.6B cold process repeats and unchanged 4B mixed outputs."""
from argparse import ArgumentParser
from pathlib import Path

from tokenizers import Tokenizer

from check_mixed_native import NATIVE, WORKER, evaluate, reference, tokens
from check_serial import identity, measure, rates, read, schedule_digest, serial_panel
from check_staggered import score
from staggered_panel import quality_rows, schedule

DATA = Path(__file__).resolve().parents[2]/"evidence/agent-mix/small-window"
CURRENT = "df1e050acb3aa3b30354c7bd7243cb6d91a4a5d5674578be7507d33829555372"


def load(name, panel, checkpoint, *, folder=DATA, worker=CURRENT):
    run = read(folder, name)
    if any(run[k] != v for k, v in checkpoint.items()) or run["schedule"] != schedule_digest(panel):
        raise ValueError("different GPU, checkpoint or inputs")
    if name.startswith("vllm"):
        cfg = run["runtime"]
        if (run["version"] != "0.35.0" or run["cap"] != 2048 or not run["chunked"]
                or cfg != read(DATA, "vllm")["runtime"] or cfg["reduction"]["bf16_reduced"]
                or any(cfg[k] != "torch.bfloat16" for k in ("dtype", "head_dtype", "kv_dtype"))
                or cfg["kv_bytes"] != 224*2**20 or cfg["speculative"] or cfg["prefix"]
                or cfg["quantization"] is not None or cfg["temperature"] or cfg["max_tokens"] != 64
                or not cfg["ignore_eos"] or cfg["sequences"] != 2 or cfg["max_len"] != 1024):
            raise ValueError("unexpected vLLM settings")
    else:
        profile = (WORKER, None, 2069, None) if name.startswith("previous") else (
            worker, "row-cache-28", 2507, "full")
        if (tuple(run[k] for k in ("worker", "layout", "resident", "bf16_reduction")) != profile
                or run["chunk"] or run["mixed"] or run["slice_ms"] is not None
                or run["version"] != "MuxRT math-preview"):
            raise ValueError("unexpected MuxRT settings")
    for i, (trial, cases) in enumerate(zip(run["trials"], panel, strict=True)):
        for j, (row, (_, length)) in enumerate(zip(trial, cases, strict=True)):
            if row["id"] != len(cases)*i+j+1 or len(row["tokens"]) != length:
                raise ValueError("incomplete stream")
        if len(cases) == 2 and not 100000 <= trial[1]["accepted"]-trial[0]["accepted"] <= 120000:
            raise ValueError("different quality arrival schedule")
    return run


def check(model):
    checkpoint = identity(model)
    panel = serial_panel(checkpoint["files"]["tokenizer.json"])
    for suffix in ("", "2"):
        stock = measure(panel, load("vllm"+suffix, panel, checkpoint), False)
        native = measure(panel, load("final"+suffix, panel, checkpoint), True)
        same = sum(a[-1] == b[-1] for a, b in zip(native, stock, strict=True))
        print("MuxRT", rates(native), "vLLM", rates(stock), "same completions", same)
        if any(x <= y for x, y in zip(rates(native), rates(stock), strict=True)):
            raise ValueError("throughput regression")
    for name in ("final", "vllm"):
        if tokens(DATA, name) != tokens(DATA, name+"2"):
            raise ValueError("different output on repeat")
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    retained = True
    for held, label in enumerate(("quality", "holdout")):
        panel = schedule(model, True, holdout=held)
        tasks = quality_rows(model, holdout=held)
        passed = {}
        for engine in ("vllm", "previous", "final"):
            run = load(engine+"-"+label, panel, checkpoint)
            answers = [[r["tokens"] for r in pair] for pair in run["trials"]]
            grades, _ = score(tokenizer, *tasks, answers)
            passed[engine] = {(j, i) for j, col in enumerate(grades) for i, ok in enumerate(col) if ok}
        print(label, {k: len(v) for k, v in passed.items()})
        for control in ("vllm", "previous"):
            lost = passed[control]-passed["final"]
            print(control, "lost", [tasks[j][i]["id"] for j, i in sorted(lost)])
            retained &= not lost
    return retained


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("small", "bf16", "nvfp4"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    retained = check(args.small)
    for mode in ("bf16", "nvfp4"):
        serial, expected = reference(mode, getattr(args, mode))
        evaluate(mode, serial, expected, "", CURRENT, True, DATA)
        if tokens(DATA, mode) != tokens(NATIVE, mode):
            raise ValueError("4B outputs changed")
    if not retained:
        raise SystemExit("Historical quality retention remains open")
