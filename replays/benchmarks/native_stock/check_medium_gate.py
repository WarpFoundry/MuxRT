"""Check cached gate projections, ABBA latency and full BF16 continuations."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from statistics import median

from check_serial import DATA, CURRENT, GRANTS, check_configuration, measure, read, serial_panel
from check_rotary_table import compare
from medium_gate import prompts

ROOT = DATA/"serial"
WIDE = "73de52e09417e695625a1d8bcab54acc4259125e558900c5f5797a7fbce29841"


def check():
    run = read(ROOT, "medium")
    old = read(ROOT, "bf16-native")
    if any(old[k] != run[k] for k in ("files", "gpu")):
        raise ValueError("different projection test model or GPU")
    totals = [0, 0]
    shapes = product(range(36), range(17, 33), range(2))
    for key, record in zip(shapes, run["comparisons"], strict=True):
        layer, width, full, errors = record
        if (layer, width, full) != key or not 0 <= errors <= width*19456:
            raise ValueError("invalid projection sweep")
        if errors and (full or width > 20):
            raise ValueError("unexpected BF16 projection difference")
        totals[full] += errors
    if totals != [18612389, 0]:
        raise ValueError("changed reduction comparison")
    print("differences from default and full reductions", totals)

    sizes = [list(map(len, group)) for group in prompts(old["tokenizer"])]
    baseline = None
    samples = {name: [[], []] for name in ("old", "new")}
    for name in ("old1", "new1", "new2", "old2"):
        expected = CURRENT if name.startswith("old") else WIDE
        arm = run[name]
        if (arm["worker"] != expected or len(arm["trials"]) != 7
                or any(arm[k] != old[k] for k in ("layout", "plugin", "bf16_reduction"))):
            raise ValueError("unexpected projection timing configuration")
        for i, trial in enumerate(arm["trials"]):
            tokens = []
            elapsed = [0, 0]
            for (shape, ids, us), lengths in zip(trial, sizes, strict=True):
                if shape != lengths or len(ids) != len(shape) or us <= 0:
                    raise ValueError("invalid projection timing")
                tokens.append(ids)
                elapsed[len(ids)-1] += us
            if baseline is None:
                baseline = tokens
            if tokens != baseline:
                raise ValueError("gate cache changed an output")
            if i:
                for j, total in enumerate(elapsed):
                    samples[name[:3]][j].append(total)
    for before, after in zip(samples["old"], samples["new"], strict=True):
        previous, current = median(before), median(after)
        print("sum in ms", previous/1000, current/1000, "reduction %", round(100*(1-current/previous), 2))
        if current >= previous:
            raise ValueError("no improvement in short prefill")

    panel = serial_panel(old["tokenizer"])
    new = read(ROOT, "bf16-wide")
    check_configuration("bf16", panel, old, read(ROOT, "bf16-vllm"))
    if new["worker"] != WIDE or any(new[k] != old[k] for k in old if k not in ("worker", "trials")):
        raise ValueError("changed serial profile")
    a, b = measure(panel, old, True), measure(panel, new, True)
    if any(x[-1] != y[-1] for x, y in zip(a, b, strict=True)):
        raise ValueError("changed serial output")
    print("unchanged serial continuations", len(a))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    check()
    compare("bf16", args.model, candidate=(ROOT, WIDE, GRANTS["bf16"]))
