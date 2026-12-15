"""Verify BF16 full-reduction accuracy and both single and mixed service rates."""
from argparse import ArgumentParser
from pathlib import Path

from tokenizers import Tokenizer

from chunk_invariance import validate
from check_deployed_reduction import DATA, FOLDER, audit, quality_rows, schedule, score
from check_serial import GRANTS, check_configuration, identity, measure, paired_interval, rates
from check_medium_gate import ROOT, read, serial_panel

RESULT = ROOT/"post"
WORKER = "31ecab2c7a18a44b8e54b57d73b1376c626cc66c2f923200d8dfd76a4b2558b3"


def candidate(name, holdout=False):
    path = Path("holdout") if holdout else Path()
    run = read(RESULT/path, "bf16-"+name)
    before = read(ROOT/path, "bf16-"+("wide" if name == "serial" else name))
    if run["worker"] != WORKER or any(run[k] != before[k] for k in before if k not in ("trials", "worker")):
        raise ValueError("different deployment or schedule")
    return run


def serial(model):
    new = candidate("serial")
    stock = read(ROOT, "bf16-vllm")
    if identity(model)["files"] != new["files"]:
        raise ValueError("different supplied weights")
    panel = serial_panel(new["tokenizer"])
    check_configuration("bf16", panel, read(ROOT, "bf16-native"), stock)
    serial_rates(panel, new, stock)


def serial_rates(panel, new, stock):
    a, b = measure(panel, new, True), measure(panel, stock, False)
    if [x[-1] for x in a] != [x[-1] for x in b] or any(x[-1] != y[-1] for x, y in zip(a, reversed(a))):
        raise ValueError("different serial output")
    print("serial prompt, decode, client", rates(a), rates(b))
    print("paired gain intervals", [paired_interval(a, b, j) for j in (1, 2, 3)])
    if any(x <= y for x, y in zip(rates(a), rates(b))):
        raise ValueError("missing serial throughput improvement")


def mixed(model, quality=False, holdout=False):
    panel = schedule(model, quality, holdout=holdout)
    name = "quality-final" if quality else "timing-final"
    candidate(name, holdout)
    path = Path("holdout") if holdout else Path()
    perf, tokens = audit("bf16", name, panel, candidate=RESULT/path, worker=WORKER,
                         bf16_cap=256, resident=GRANTS["bf16"])
    reference, expected = audit("bf16", ("quality-" if quality else "")+"vllm-0", panel,
                                controls=DATA/path if holdout else FOLDER, full_reduction=True)
    if not quality:
        print("mixed", perf, reference)
        if tokens != expected or any(perf[k] <= reference[k] for k in
                                     ("incoming_tokens_per_s", "ongoing_tokens_per_s")):
            raise ValueError("mixed tokens or rates failed")
        return
    tasks = quality_rows(model, holdout=holdout)
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    grades, baseline = [score(tokenizer, *tasks, rows)[0] for rows in (tokens, expected)]
    misses = [task["id"] for column, actual, target in zip(tasks, grades, baseline, strict=True)
              for task, ok, required in zip(column, actual, target, strict=True) if required and not ok]
    equal = sum(a == b for pair, ref in zip(tokens, expected, strict=True)
                for a, b in zip(pair, ref, strict=True))
    print("holdout" if holdout else "original", list(map(sum, grades)), list(map(sum, baseline)),
          "equal streams", equal, "misses", misses)
    previous = read(ROOT/path, "bf16-quality-final")
    old = score(tokenizer, *tasks, [[row["tokens"] for row in pair] for pair in previous["trials"]])[0]
    lost = [task["id"] for column, actual, before in zip(tasks, grades, old, strict=True)
            for task, ok, was_ok in zip(column, actual, before, strict=True) if was_ok and not ok]
    print("lost relative to previous MuxRT", lost)
    if misses:
        raise ValueError("lost reference answers")


def budgets(model):
    previous = read(DATA, "full")
    current = read(RESULT, "full")
    if current["worker"] != WORKER or any(current[k] != previous[k] for k in previous
                                          if k not in ("worker", "trials")):
        raise ValueError("changed chunk replay configuration")
    before, _ = validate(model, previous)
    after, changed = validate(model, current)
    if changed:
        raise ValueError("output depends on chunk budget")
    tok = Tokenizer.from_file(str(model/"tokenizer.json"))
    print("budget changes", [(k, tok.decode(before[k][0]), tok.decode(after[k][0]))
                             for k in before if before[k] != after[k]])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    serial(args.model)
    mixed(args.model)
    mixed(args.model, True)
    mixed(args.model, True, True)
    budgets(args.model)
