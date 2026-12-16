"""Recompute native down-projection quality from full prompt and token streams."""
from argparse import ArgumentParser
from pathlib import Path

from tokenizers import Tokenizer

from check_four import ROOT, SEED, measure, read
from check_staggered import score
from four_split import PANELS
from staggered_panel import four_panel, identity, quality_rows, schedule_digest

FOLDER = ROOT/"stream/split"
WORKER = "47f39642f38fb3e976b53a9b337a5547ac8d84d4df66ea2b42bd4b971987426e"


def compare(model, seed, variants, base, tokenizer):
    panel = four_panel(model, seed)
    tasks = quality_rows(model, quality_seed=seed)

    labels = [task["id"] for pair in zip(*tasks, strict=True) for task in pair]
    if len(set(labels)) != len(labels):
        raise ValueError("duplicate task IDs")

    def grade(output):
        grades, _ = score(tokenizer, *tasks, zip(output[::2], output[1::2], strict=True))
        return {tasks[j][i]["id"] for j, col in enumerate(grades) for i, ok in enumerate(col) if ok}

    stock = read(FOLDER, f"{seed}-stock")
    config = dict(read(ROOT/"readout", "nvfp4-vllm"), schedule=schedule_digest(panel))
    if (any(stock[k] != config[k] for k in config if k != "trials") or
            any(stock[k] != base[k] for k in ("files", "gpu"))):
        raise ValueError("changed stock settings")
    ref = measure(panel, stock["trials"], False)[1]
    required = grade(ref)
    evidence = {"stock": required}
    for parts in variants:
        run = read(FOLDER, f"{seed}-{parts}")
        anchor = dict(base, schedule=schedule_digest(panel), worker=WORKER, parts=parts)
        if any(run[k] != v for k, v in anchor.items() if k != "trials"):
            raise ValueError("changed inputs or deployment")
        _, output, steps = measure(panel, run["trials"], True)
        if steps != 16*63:
            raise ValueError("missing shared steps")
        passed = grade(output)
        evidence[parts] = passed
        if parts == 1:
            original = output
            release = base if seed == SEED else read(FOLDER, f"{seed}-release")
            settings = dict(base, schedule=schedule_digest(panel))
            if any(release[k] != v for k, v in settings.items() if k != "trials"):
                raise ValueError("unexpected production settings")
            if measure(panel, release["trials"], True)[1] != original:
                raise ValueError("control changed production tokens")
        print(seed, parts, len(passed), "first differences",
              sum(a[0] != b[0] for a, b in zip(original, output, strict=True)),
              "lost", sorted(evidence[1]-passed), "gained", sorted(passed-evidence[1]))
    print(seed, "vLLM", len(required))
    for parts in variants:
        print(parts, "missed", sorted(required-evidence[parts]), "gained", sorted(evidence[parts]-required))
    for label, left, right in zip(labels, original, ref, strict=True):
        if (label in required) != (label in evidence[1]):
            first = next(i for i, (x, y) in enumerate(zip(left, right, strict=True)) if x != y)
            print(seed, label, "first divergence", first, "native correct", label in evidence[1])
    if seed == SEED:
        for root in (ROOT, ROOT/"reverse", ROOT/"readout"):
            stock = read(root, "nvfp4-vllm")
            if any(stock[k] != base[k] for k in ("files", "gpu", "schedule")):
                raise ValueError("different reference")
            required = grade(measure(panel, stock["trials"], False)[1])
            for parts in variants:
                print(root.name, parts, "missed vLLM items", sorted(required-evidence[parts]))
    return evidence, {tuple(ids) for group in panel for ids, _ in group}


def audit(model):
    base = read(ROOT/"readout", "new-a")
    if any(base[k] != v for k, v in identity(model).items()):
        raise ValueError("different model or device")
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    seen = set()
    totals = {}
    for seed, variants in PANELS.items():
        results, prompts = compare(model, seed, variants, base, tokenizer)
        if len(prompts) != 64 or seen & prompts:
            raise ValueError("repeated prompt")
        seen.update(prompts)
        for key, passed in results.items():
            totals.setdefault(key, set()).update((seed, label) for label in passed)
    failed = False
    for anchor in (1, "stock"):
        for parts in (1, 2, 4):
            if parts == anchor:
                continue
            left, right = totals[anchor], totals[parts]
            print(anchor, "vs", parts, "correct", len(left), len(right),
                  "losses", len(left-right), "gains", len(right-left))
            failed |= bool(left-right)
    if failed:
        raise SystemExit("Per-item retention failed")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    audit(parser.parse_args().model)
