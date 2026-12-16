"""Require retained labeled successes and faster BF16 streaming in both service orders."""
from argparse import ArgumentParser
from hashlib import sha256
from vllm_runtime import bf16_kv_bytes
import json
from pathlib import Path

from tokenizers import Tokenizer

from check_client_burst import check_budget, measure_stream, read, verify
from staggered_panel import identity, schedule_digest
from terminal_answers import questions


def answers(tokenizer, tasks, output):
    correct = set()
    for row, tokens in zip(tasks, output, strict=True):
        text = tokenizer.decode(tokens, skip_special_tokens=False)
        answer = text.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip()
        if answer.replace(", ", ",") == row["answer"]:
            correct.add(row["id"])
    return correct


def by_input_size(cases, trials):
    """Group complete bursts by total prompt tokens, preserving delivery clocks."""
    groups = {}
    for case, rows in zip(cases, trials, strict=True):
        size = sum(len(ids) for ids, _ in case)
        groups.setdefault(size, []).append((case, rows))
    for size, pairs in sorted(groups.items()):
        rates, _, _, early = measure_stream(*zip(*pairs))
        yield size, len(pairs), rates, early


def check_opening(old, new, profile, limit):
    """Verify a same-worker comparison with only the opening cap changed."""
    if not 2 <= limit <= 1024 or "bf16_opening_limit" in profile:
        raise ValueError("expected the stock descriptor and an explicit opening limit")
    settings = dict(profile, max_sessions=4, bf16_single_copy=True, bf16_prefill_cache=True)
    for run, cap in ((old, None), (new, limit)):
        if cap:
            settings["bf16_opening_limit"] = cap
        raw = json.dumps(settings, ensure_ascii=False, sort_keys=True, indent=2).encode()
        if (run.get("plugin") != sha256(raw).hexdigest() or run.get("bf16_opening_limit") != cap
                or run.get("resolved_opening_limit") != cap):
            raise ValueError("unexpected opening descriptor or resolved limit")
    if any(old[k] != new[k] for k in ("worker", "layout", "version")):
        raise ValueError("opening comparison changed worker or storage")


def audit(root, model, profile, seed, development=False, budget_mib=None, by_size=False, opening_limit=None):
    cfg = json.loads((model/"config.json").read_text())
    if cfg.get("quantization_config") or cfg.get("torch_dtype", cfg.get("dtype")) != "bfloat16":
        raise ValueError("expected unquantized BF16 checkpoint")
    kv = bf16_kv_bytes(cfg, 4)
    tasks, cases = questions(model, profile, seed)
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    expected = dict(identity(model), seed=seed, schedule=schedule_digest(cases))
    results = {}
    passed = True
    required = set()
    deployments = {}
    orders = ("ab",) if development else ("ab", "ba")
    tags = [f"{order}-{engine}" for order in orders for engine in ("muxrt", "vllm")]
    for tag in ["previous", *tags]:
        run = read(root, tag)
        engine = "vllm" if tag.endswith("vllm") else "muxrt"
        verify(run, expected, engine, "bf16", kv)
        passed &= check_budget(run, budget_mib)
        trials = run.pop("trials")
        rates, _, output, _ = measure_stream(cases, trials)
        if by_size:
            arrivals = [row["ns"][0] for burst in trials for row in burst]
            print(tag, "mean first token ms", round(sum(arrivals)/len(arrivals)/1e6, 3))
            for size, count, group, early in by_input_size(cases, trials):
                print(tag, "input tokens", size, "bursts", count, "input/decode/end-to-end",
                      *(round(n, 2) for n in group), "early", early)
        solved = answers(tokenizer, tasks, output)
        if tag == "previous" or engine == "vllm":
            required |= solved
        key = tag if tag == "previous" else engine
        if deployments.setdefault(key, run) != run:
            raise ValueError("deployment changed across orders")
        results[tag] = rates, solved, output
        long_count = sum(r["id"] in solved for r in tasks[32:])
        print(tag, "correct short/long", len(solved)-long_count, long_count,
              "prefill/decode", *(round(n, 2) for n in rates[:2]))
    old, new = deployments["previous"], deployments["muxrt"]
    if opening_limit is not None:
        check_opening(old, new, json.loads(profile.read_text()), opening_limit)
    elif old["worker"] == new["worker"] or any(old[k] != new[k] for k in ("plugin", "layout", "version")):
        raise ValueError("expected distinct workers on the same deployment")
    for order in orders:
        native, correct, output = results[order+"-muxrt"]
        stock, reference, control = results[order+"-vllm"]
        first = sum(a[0] != b[0] for a, b in zip(output, control, strict=True))
        gains = [100*(x/y-1) for x, y in zip(native[:2], stock[:2], strict=True)]
        changed = sum(x != y for x, y in zip(output, results["previous"][2], strict=True))
        print(order, "gain %", *(round(n, 2) for n in gains), "lost", sorted(required-correct),
              "gained vs current", sorted(correct-reference), "changed vs previous", changed,
              "different first tokens vs vLLM", first)
        passed &= required <= correct and (development or min(gains) > 0)
    return passed


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--seed", type=int, default=408024)
    parser.add_argument("--development", action="store_true", help="single-order quality diagnosis only")
    parser.add_argument("--budget-mib", type=int, help="check sampled peaks and native planning limit")
    parser.add_argument("--by-size", action="store_true", help="report separate rates by total burst input")
    parser.add_argument("--opening-limit", type=int, help="compare pinned prefill views on the same worker")
    raise SystemExit(0 if audit(**vars(parser.parse_args())) else 1)
