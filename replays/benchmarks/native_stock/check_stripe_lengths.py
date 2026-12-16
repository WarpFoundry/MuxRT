"""Audit sustained single and paired decode and serial long-context NVFP4."""
from argparse import ArgumentParser
from pathlib import Path

from tokenizers import Tokenizer

from check_decode_turns import sustained
from check_extended import (ROOT, DIGEST, extended_panel, extended_rows, identity, measure,
                            rates, read, schedule_digest, span_events)
from check_four_readout import WORKER as OLD
from check_four_stripes import DATA, WORKER as NEW

FOLDER = DATA/"lengths"
HEAD_MAJOR = "2009ab1f9cdebc27ff113b64b8cc05944bf74e728debc8b0e19f0db04afd76d8"


def check(model):
    panel = extended_panel(model)
    tasks = extended_rows(model)
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    base = read(ROOT, "nvfp4-native")
    stock = read(ROOT, "nvfp4-vllm")
    if (schedule_digest(panel) != DIGEST or
            any(r["schedule"] != DIGEST for r in (base, stock)) or
            any(r[k] != v for k, v in identity(model).items() for r in (base, stock))):
        raise ValueError("changed model, hardware or prompts")
    turns = sustained(FOLDER, OLD, NEW)
    print("sustained", turns)
    passed = all(run["faster"] == 8 and run["change_pct"] > 0 for run in turns.values())
    reference = measure(panel, base, True, event_times=span_events)
    # The historical extended panel used the math-preview CLI. All six
    # current native replays use the same CLI as the four-way comparison.
    base = dict(base, version="MuxRT 0.1.0")

    def grade(rows):
        correct = set()
        for i, (row, task) in enumerate(zip(rows, tasks+tasks[::-1], strict=True)):
            if rows[-1-i][-1] != row[-1]:
                raise ValueError("order-dependent output")
            text = tokenizer.decode(row[-1], skip_special_tokens=False)
            answer = text.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip()
            if i < len(tasks) and answer == task["answer"]:
                correct.add(len(task["tokens"]))
        return correct

    def sample(name, config, native):
        data = read(FOLDER, name)
        if any(data[k] != v for k, v in config.items() if k != "trials"):
            raise ValueError("changed configuration "+name)
        rows = measure(panel, data, native, event_times=span_events)
        if native and any(a[-1] != b[-1] for a, b in zip(reference, rows, strict=True)):
            raise ValueError("changed continuation "+name)
        print(name, rates(rows), "correct lengths", sorted(grade(rows)))
        return rows

    correct = grade(reference)
    fresh = sample("stock", stock, False)
    archived = measure(panel, stock, False, event_times=span_events)
    for rows in (fresh, archived):
        print("missed", sorted(grade(rows)-correct), "gained", sorted(correct-grade(rows)))
        passed &= grade(rows) <= correct
    for suffix in ("a", "b"):
        old = sample("old-"+suffix, dict(base, worker=OLD), True)
        config = dict(base, worker=NEW, layout="fp4-all", resident=7137)
        new = sample("new-"+suffix, config, True)
        head = sample("head-"+suffix, dict(config, worker=HEAD_MAJOR), True)
        for label, before, after in (("stripes", old, new), ("KV order", new, head),
                                     ("vs stock", fresh, new)):
            delta = [100*(sum(r[i] for r in before)/sum(r[i] for r in after)-1) for i in (1, 2)]
            print(label, "prefill/decode %", [round(v, 2) for v in delta])
            if label == "stripes":
                passed &= delta[1] > 0
            if label == "vs stock":
                passed &= min(delta) > 0
                for i in range(len(tasks)):
                    indices = (i, -1-i)
                    for field in (1, 2):
                        if sum(new[j][field] for j in indices) >= sum(fresh[j][field] for j in indices):
                            print("slower at", new[i][0], "phase", field)
                            passed = False
    if not passed:
        raise SystemExit("Sustained or long-context comparison failed")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    check(parser.parse_args().model)
