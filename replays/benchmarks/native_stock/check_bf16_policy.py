"""Verify workspace and reduction policy separately on the archived BF16 runs."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path

from tokenizers import Tokenizer

from bf16_sites import MASKS
from check_down_reduction import ROOT, BINARY, SPAN, audit, receipt, schedule, score, quality_rows, validate
from check_staggered import read

FOLDER = ROOT/"bfproj"
WORKER = "d2df67b33dbee22531294c4c6ad7d3114a33f1fa77c2e533355597789ef947e5"


def survey():
    sizes = (1, 2, 8, 16, 32, 52, 64, 96, 125, 126, 128, 159, 192, 224, 250, 251, 256,
             267, 320, 480, 512, 751, 796, 960)
    projections = ((6144, 2560), (2560, 4096), (19456, 2560), (2560, 9728))
    for name in ("grid", "strict"):
        lines = (FOLDER/(name+".txt")).read_text().splitlines()
        shapes = product(projections, sizes, (0, 64, 256, 512, 1024, 2048, 4096))
        mismatches = {p: 0 for p in projections}
        for ((m, k), n, kib), line in zip(shapes, lines, strict=True):
            *dims, errors, us = line.split()
            if list(map(int, dims)) != [m, k, n, kib] or not 0 <= int(errors) <= n*m or not float(us) > 0:
                raise ValueError("invalid shape or time")
            if kib == 4096 and n > 1:
                mismatches[m, k] += int(errors)
        print(name, "differences from 1024-row reference", mismatches)
        if any(mismatches.values()) != (name == "grid"):
            raise ValueError("unexpected multirow mismatch result")


def budgets(model):
    old = receipt("bf16", BINARY, "bf16")
    full = read(FOLDER, "full")
    if full["worker"] != WORKER or any(full[k] != old[k] for k in ("files", "gpu")):
        raise ValueError("different BF16 trial")
    base, _ = validate(model, old)
    candidate, changed = validate(model, full)
    difference = [(k, n) for k in base for n in base[k] if base[k][n] != candidate[k][n]]
    if changed or difference != [("lookup/10", 320)]:
        raise ValueError("unexpected change in output")
    cases = read(FOLDER, "sites")
    if set(cases) != set(map(str, MASKS)):
        raise ValueError("missing site intervention")
    for mask in MASKS:
        run = cases[str(mask)]
        if any(full[k] != run[k] for k in ("files", "gpu", "worker")):
            raise ValueError("different site intervention setup")
        rows = run["trials"]
        for row, ref in zip(rows, (t for t in old["trials"] if t["item"] == "lookup/10"), strict=True):
            if any(row[k] != ref[k] for k in ("item", "prompt", "limit", "cached")):
                raise ValueError("different intervention budget")
        if rows[:3] != rows[3:][::-1]:
            raise ValueError("nonrepeatable intervention")
        expected = [base["lookup/10"][r["limit"]] for r in rows[:3]]
        if mask & 8:
            expected = [candidate["lookup/10"][r["limit"]] for r in rows[:3]]
        elif mask == 2:
            expected[1] = base["lookup/10"][320]
        if [r["tokens"] for r in rows[:3]] != expected:
            raise ValueError("different reduction intervention result")
        print(mask, expected)


def compare(model):
    timing = schedule(model, False)
    items = schedule(model, True)
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    tasks = quality_rows(model)
    results = []
    for name, options in (
            ("deployed", dict(candidate=SPAN, worker=BINARY, bf16_cap=256)),
            ("trial", dict(candidate=FOLDER, worker=WORKER, bf16_cap=256)),
            ("vLLM full", dict(controls=FOLDER, full_reduction=True))):
        stock = "controls" in options
        rates, streams = audit("bf16", "vllm-0" if stock else "timing-final", timing, **options)
        _, pairs = audit("bf16", "quality-vllm-0" if stock else "quality-final", items, **options)
        grades, _ = score(tokenizer, *tasks, pairs)
        print(name, rates, [sum(group) for group in grades])
        results.append((streams, grades))
    if results[1] != results[2] or results[0][1] != results[1][1]:
        raise ValueError("different timing tokens or quality grades")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    survey()
    budgets(args.model)
    compare(args.model)
