"""Audit one prompt followed by incremental KV steps on identical canonical tokens."""
from argparse import ArgumentParser
from pathlib import Path

from check_answer_likelihood import FOLDER, identity, metrics, parity, prompts, read, validate
from check_likelihood_caps import compare

DATA = FOLDER/"decode"
WORKER = "1f77d08b02fb5a66d772a5dfb41da2f52881d872cdf33041015c8d092b125d25"


def phases(panel, graphs):
    expected = [int(i > 0) for *_, answer in panel for i in range(len(answer))]
    if graphs != expected:
        raise ValueError("wrong graph history")
    return [i for i, g in enumerate(graphs) if not g], [i for i, g in enumerate(graphs) if g]


def differences(a, b):
    changes = compare(a, b)
    errors = [max(abs(x[k]-y[k]) for k in (2, 3)) for x, y in zip(a, b, strict=True)]
    return dict(**changes, over_tolerance=sum(e > 1e-5 for e in errors), worst=max(errors))


def overlap(answer, winners, mixed):
    if len(mixed) < len(answer):
        raise ValueError("truncated free generation")
    for j, (target, winner) in enumerate(zip(answer, winners, strict=True)):
        if winner != mixed[j]:
            return j+1, True
        if mixed[j] != target:
            return j+1, False
    return len(answer), False


def shared_prefix(mode, panel, rows, stock):
    from collections import defaultdict
    from check_answer_likelihood import BF16, NVFP4
    from check_full_post import DATA as FULL, FOLDER as CONTROL
    from check_likelihood_caps import BASE, HOLDOUT

    trials = {}
    for held in (False, True):
        folder = (BF16 if mode == "bf16" else NVFP4)/("holdout" if held else "")
        if stock:
            if mode == "bf16":
                folder = FULL/"holdout" if held else CONTROL
            else:
                folder = HOLDOUT/"original" if held else BASE
        trials[held] = read(folder, mode+("-quality-vllm-0" if stock else "-quality-final"))["trials"]
    index = defaultdict(int)
    pos = count = 0
    mismatches = []
    for held, column, key, _, answer in panel:
        i = index[held, column]
        index[held, column] += 1
        tokens = trials[held][i][int(column == "lookup")]["tokens"]
        tested, changed = overlap(answer, [r[0] for r in rows[pos:pos+len(answer)]], tokens)
        if changed:
            mismatches.append((held, key, tested))
        count += tested
        pos += len(answer)
    print("stock" if stock else "native", "shared-prefix picks", count, "different", mismatches)
    return mismatches


def report(mode, model):
    panel = list(prompts(model))
    native, stock = [read(DATA, mode+"-"+key) for key in ("native", "stock")]
    if identity(model)["files"] != native["files"]:
        raise ValueError("wrong checkpoint")
    validate(mode, panel, native, stock, worker=WORKER, replay=True)
    first, steps = phases(panel, native["graphs"])
    if (len(first), len(steps)) != (128, 1531):
        raise ValueError("incomplete panel")
    for run, key in ((native, "native"), (stock, "stock")):
        if shared_prefix(mode, panel, run["rows"], key == "stock"):
            raise ValueError("mixed generation differs on a shared prefix")
        base = read(FOLDER, mode+"-"+key)
        parity([run["rows"][i] for i in first], [base["rows"][i] for i in first])
        print(mode, key, "vs fresh prefill", differences(run["rows"], base["rows"]))
    for label, indices in (("first", first), ("decode", steps)):
        a, b = [[r["rows"][i] for i in indices] for r in (native, stock)]
        print(mode, label, metrics(a), metrics(b), differences(a, b))
    parity(native["rows"], stock["rows"])
    print(mode, "all", metrics(native["rows"]), metrics(stock["rows"]))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("bf16", "nvfp4"))
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    report(args.mode, args.model)
