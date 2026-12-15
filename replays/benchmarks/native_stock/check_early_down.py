"""Audit early NVFP4 down ordering with paired quality and ABBA serial runs."""
from argparse import ArgumentParser
from pathlib import Path

from check_auto_reduction import ROOT, serial_panel
from check_pack_sites import DATA, WORKERS, inspect, read, verify_checkpoint
from check_serial import check_configuration, measure, rates

FOLDER = DATA/"order/early"
WORKER = "949d058d7ab175e6fc749ebaa18602d2f94042963cdefc4b6c0f9ac9255984ab"


def quality(path, panel):
    yield "release", WORKERS["release"], DATA/"release"/path
    yield "early", WORKER, FOLDER/"probe"/path


def differences(rows, target):
    changed = []
    for i, (a, b) in enumerate(zip(rows, target, strict=True)):
        if len(a[-1]) != len(b[-1]):
            raise ValueError("different output length")
        if a[0] != b[0]:
            raise ValueError("different prompt length")
        if a[-1] != b[-1]:
            first = next(j for j, (x, y) in enumerate(zip(a[-1], b[-1], strict=True)) if x != y)
            changed.append((i, first))
    return changed


def serial():
    ref = read(DATA, "nvfp4-serial")
    stock = read(ROOT, "nvfp4-vllm")
    panel = serial_panel(ref["tokenizer"])
    base = read(ROOT, "nvfp4-native")
    check_configuration("nvfp4", panel, base, stock)
    if (ref["worker"] != WORKERS["release"] or ref["version"] != "MuxRT math-preview"
            or any(ref[k] != v for k, v in base.items() if k not in ("worker", "version", "trials", "plugin"))):
        raise ValueError("different reference profile")
    target = measure(panel, stock, False)
    if differences(measure(panel, ref, True), target):
        raise ValueError("release no longer matches archived control")
    print("vLLM prompt, decode, client", rates(target))
    runs = {"release": [], "probe": []}
    for arm in ("release1", "probe1", "probe2", "release2"):
        key = arm[:-1]
        run = read(FOLDER/arm, "nvfp4-serial")
        expected = WORKER if key == "probe" else WORKERS["release"]
        if (run["worker"] != expected or any(run[k] != v for k, v in ref.items() if k not in ("worker", "trials"))):
            raise ValueError("different serial deployment")
        rows = measure(panel, run, True)
        if differences(rows, rows[::-1]):
            raise ValueError("forward and reverse generation disagree")
        if runs[key] and differences(rows, runs[key]):
            raise ValueError("repeated generation changed")
        runs[key].extend(rows)
        print(arm, rates(rows))
    if differences(runs["release"][:len(panel)], target):
        raise ValueError("release changed output")
    changed = differences(runs["probe"][:len(panel)], target)
    print("different sequences and first differing positions", changed)
    a, b = rates(runs["release"]), rates(runs["probe"])
    print("pooled release", a, "early", b, "relative %", [round(100*(y/x-1), 3) for x, y in zip(a, b)])
    return not changed and all(x > y for x, y in zip(b, rates(target)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    verify_checkpoint(args.model)
    results = [inspect(args.model, held, quality) for held in (False, True)]
    passed = serial()
    if not passed or any(row[0] for row in results):
        raise SystemExit("Early down did not pass all serial and quality checks")
