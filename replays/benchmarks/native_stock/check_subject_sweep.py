"""Score each unconstrained first token and check retention across both orders."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from check_client_burst import read, verify
from check_matched_bf16 import checkpoint
from staggered_panel import identity
from subject_sweep import HELD, ORDERS, panel
from vllm_runtime import bf16_kv_bytes

LABELS = "1f9538160ed3e06d402aa2e0fc45292322ae06ad00d6e25e585ed5ce6bb38c19"
PREFIX = "aa198c2c1103d7c4dd772f8f673e73f2e805a307543427b62fa49068dbebc87b"


def measure(labels, trials, width, vocab):
    rows = labels["rows"]
    if width not in (1, 4) or len(trials)*width != len(rows):
        raise ValueError("incomplete panel")
    index = 0
    clocks = []
    invalid = 0
    tokens, correct, subjects = [], set(), Counter()
    for group in trials:
        if len(group) != width:
            raise ValueError("wrong active width")
        clocks.append(max(r["ns"][0] for r in group))
        for r in group:
            t, = r["tokens"]
            ns, = r["ns"]
            if type(t) is not int or not 0 <= t < vocab or type(ns) is not int or ns <= 0:
                raise ValueError("invalid response or timing")
            row = rows[index]
            tokens.append(t)
            valid = [labels["letters"][letter] for letter in "ABCDEFGHIJ"[:row["choices"]]]
            invalid += t not in valid
            if t == labels["letters"][row["answer"]]:
                correct.add(row["id"])
                subjects[row["subject"]] += 1
            index += 1
    return dict(tokens=tokens, correct=correct, subjects=subjects, invalid=invalid, ns=sum(clocks), clocks=clocks)


def changed(left, right):
    return sum(x != y for x, y in zip(left["tokens"], right["tokens"], strict=True))


def audit(data, model, folder, prefix=False, candidate=False, profile=False):
    labels, cases = panel(data, model, prefix)
    raw = (folder/"labels.json").read_bytes()
    if sha256(raw).hexdigest() != (PREFIX if prefix else LABELS) or labels != json.loads(raw):
        raise ValueError("different panel")
    config = json.loads((model/"config.json").read_text())
    machine = identity(model)
    checkpoint(model, machine["files"])
    expected = dict(machine, schedule=labels["schedule"])
    kv = bf16_kv_bytes(config, 4)
    total = sum(len(ids) for ids, _ in cases)
    configs, results = {}, {}
    for pair, order in enumerate(ORDERS):
        for engine in order:
            run = read(folder, f"{pair}-{engine}")
            verify(run, expected, engine, "bf16", kv, max_tokens=1)
            trials = run.pop("trials")
            widths = run.pop("widths")
            if (widths != ([1, 4] if pair == 0 else [4, 1]) or list(trials) != list(map(str, widths))
                    or configs.setdefault(engine, run) != run):
                raise ValueError("configuration or width order changed")
            for width in widths:
                item = measure(labels, trials[str(width)], width, config["vocab_size"])
                results[pair, engine, width] = item
                print(pair, engine, width, "correct", len(item["correct"]), "invalid", item["invalid"],
                      "input/s", round(total*1e9/item["ns"], 1),
                      "by subject", [item["subjects"][s] for s in HELD])
            print(pair, engine, "width changes", changed(results[pair, engine, 1], results[pair, engine, 4]))
    if profile:
        run = read(folder, "profile")
        verify(run, expected, "muxrt", "bf16", kv, max_tokens=1)
        if (run["widths"] != [1, 4] or run["bf16_post_norm"] != "striped"
                or run["bf16_opening_limit"] != 256 or run["resolved_opening_limit"] != 256
                or run["layout"] != configs["muxrt"]["layout"]):
            raise ValueError("wrong profile")
        previous = read(folder, "candidate")
        verify(previous, expected, "muxrt", "bf16", kv, max_tokens=1)
        matched = True
        for width in (1, 4):
            item = measure(labels, run["trials"][str(width)], width, config["vocab_size"])
            old = measure(labels, previous["trials"][str(width)], width, config["vocab_size"])
            diffs = [changed(item, c) for c in [old, results[0, "vllm", width], results[1, "vllm", width]]]
            print("profile", width, "correct", len(item["correct"]), "different from candidate and vLLM",
                  diffs, "input/s", round(total*1e9/item["ns"], 1))
            matched &= not any(diffs)
        return matched
    if candidate:
        run = read(folder, "candidate")
        verify(run, expected, "muxrt", "bf16", kv, max_tokens=1)
        trials = run.pop("trials")
        if (run.pop("widths") != [1, 4] or run["worker"] == configs["muxrt"]["worker"]
                or run != dict(configs["muxrt"], worker=run["worker"])):
            raise ValueError("expected only a worker change")
        retained = True
        for width in (1, 4):
            new = measure(labels, trials[str(width)], width, config["vocab_size"])
            print("candidate", width, "correct", len(new["correct"]), "invalid", new["invalid"])
            for engine in ORDERS[0]:
                controls = [results[i, engine, width] for i in (0, 1)]
                required = set.union(*(c["correct"] for c in controls))
                print(engine, "changed", [changed(new, c) for c in controls],
                      "lost", sorted(required-new["correct"]), "gained", sorted(new["correct"]-required))
                retained &= required <= new["correct"]
        return retained
    passed = True
    for width in (1, 4):
        for engine in ORDERS[0]:
            print(engine, width, "order changes", changed(results[0, engine, width], results[1, engine, width]))
        required = set.union(*(results[i, "vllm", width]["correct"] for i in (0, 1)))
        for i in (0, 1):
            a, b = results[i, "muxrt", width], results[i, "vllm", width]
            lost = required-a["correct"]
            print(i, width, "different tokens", changed(a, b), "lost from union", sorted(lost),
                  "gained vs paired baseline", sorted(a["correct"]-b["correct"]),
                  "first-window gain %", round(100*(b["ns"]/a["ns"]-1), 2))
            groups = [max(len(ids) for ids, _ in cases[j:j+width]) for j in range(0, len(cases), width)]
            for lo, hi in ((0, 128), (128, 256), (256, 512), (512, 1024)):
                indices = [j for j, size in enumerate(groups) if lo < size <= hi]
                if indices:
                    x, y = [sum(run["clocks"][j] for j in indices) for run in (a, b)]
                    print("longest", lo+1, hi, "bursts", len(indices), "gain %", round(100*(y/x-1), 2))
            passed &= not lost and a["ns"] < b["ns"]
    return passed


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("data", "model", "folder"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--prefix", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--candidate", action="store_true")
    mode.add_argument("--profile", action="store_true")
    raise SystemExit(0 if audit(**vars(parser.parse_args())) else 1)
