"""Measure residual precision variants without substituting a higher precision control."""
from argparse import ArgumentParser
from pathlib import Path

from tokenizers import Tokenizer

from check_small_window import (DATA, NATIVE, evaluate, identity, load, measure, quality_rows, rates,
                                reference, schedule, score, serial_panel, tokens)

WORKERS = {
    "carry": "71a34cd58db25fb95e1493bb3cf98fecf62a5d701f904166e44aec6dee939504",
    "round": "8db65e0e83f149d210e05672237e97f92b9c69c68709a74995d6bc4c308f4d74",
}


def compare(model, arm):
    checkpoint = identity(model)
    folder = DATA/"residual"/arm
    panel = serial_panel(checkpoint["files"]["tokenizer.json"])
    options = dict(folder=folder, worker=WORKERS[arm])
    faster = True
    for suffix in ("", "2"):
        base = measure(panel, load("vllm"+suffix, panel, checkpoint), False)
        actual = measure(panel, load("final"+suffix, panel, checkpoint, **options), True)
        print(arm, rates(actual), rates(base), "equal streams",
              sum(a[-1] == b[-1] for a, b in zip(actual, base, strict=True)))
        faster &= all(x > y for x, y in zip(rates(actual), rates(base), strict=True))
    if tokens(folder, "final") != tokens(folder, "final2"):
        raise ValueError("serial repeat diverged")
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    retained = True
    for held, name in enumerate(("quality", "holdout")):
        panel = schedule(model, True, holdout=held)
        tasks = quality_rows(model, holdout=held)
        passed = {}
        for source in ("vllm", "previous", "final", arm):
            run = (load("final-"+name, panel, checkpoint, **options) if source == arm
                   else load(source+"-"+name, panel, checkpoint))
            answers = [[r["tokens"] for r in pair] for pair in run["trials"]]
            grades, _ = score(tokenizer, *tasks, answers)
            passed[source] = {(j, i) for j, col in enumerate(grades) for i, ok in enumerate(col) if ok}
        lost = set.union(*passed.values()) - passed[arm]
        print(name, {k: len(v) for k, v in passed.items()},
              "lost", [tasks[j][i]["id"] for j, i in sorted(lost)])
        retained &= not lost
    return retained and faster


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("small", "bf16", "nvfp4"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print("FP32 residual diagnostic", compare(args.small, "carry"))
    passed = compare(args.small, "round")
    for mode in ("bf16", "nvfp4"):
        serial, expected = reference(mode, getattr(args, mode))
        for arm, worker in WORKERS.items():
            folder = DATA/"residual"/arm
            evaluate(mode, serial, expected, "", worker, True, folder)
            if tokens(folder, mode) != tokens(NATIVE, mode):
                raise ValueError("4B regression")
    if not passed:
        raise SystemExit("BF16 residual retention or timing remains open")
