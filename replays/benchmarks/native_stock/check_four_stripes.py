"""Check NVFP4 cache layout changes against production and stock four-way runs."""
from argparse import ArgumentParser
from pathlib import Path

from tokenizers import Tokenizer

from check_four import ROOT, SEED, four_panel, identity, measure, read, schedule_digest
from check_four_split import FOLDER, PANELS
from check_staggered import score
from staggered_panel import quality_rows

DATA = ROOT/"stripes"
WORKER = "b7c09bca56b19a79a7e512c0eb6350264b231315cde6a1ae9f645ca08f9dfbcb"


def audit(model):
    base = read(ROOT/"readout", "new-a")
    stock = read(ROOT/"readout", "nvfp4-vllm")
    if any(r[k] != v for k, v in identity(model).items() for r in (base, stock)):
        raise ValueError("changed checkpoint or device")
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    prompts = set()
    failed = False
    for seed in PANELS:
        panel = four_panel(model, seed)
        tasks = quality_rows(model, quality_seed=seed)
        prompts.update(tuple(ids) for group in panel for ids, _ in group)
        digest = schedule_digest(panel)

        def grade(output):
            grades, _ = score(tokenizer, *tasks, zip(output[::2], output[1::2], strict=True))
            return {tasks[j][i]["id"] for j, col in enumerate(grades) for i, ok in enumerate(col) if ok}

        def check(run, native=True, striped=False):
            expected = dict(base if native else stock, schedule=digest)
            if striped:
                expected.update(worker=WORKER, layout="fp4-all", resident=6580)
            if any(run[k] != v for k, v in expected.items() if k != "trials"):
                raise ValueError("changed deployment")
            rates, tokens, steps = measure(panel, run["trials"], native)
            if native and steps != 16*63:
                raise ValueError("incomplete four-way decode")
            return rates, tokens

        _, original = check(base if seed == SEED else read(FOLDER, f"{seed}-release"))
        passed = grade(original)
        names = ["old-a", "new-a", "new-b", "old-b"] if seed == SEED else ["new"]
        rates = {}
        for label in names:
            path = f"{model.name}-{label}" if seed == SEED else f"{seed}-{label}"
            rates[label], output = check(read(DATA, path), striped=label.startswith("new"))
            if original != output:
                raise ValueError("native token stream changed")
            print(seed, label, [round(v, 2) for v in rates[label]], len(passed))
        controls = [read(FOLDER, f"{seed}-stock")]
        if seed == SEED:
            for suffix in ("a", "b"):
                gain = rates["new-"+suffix][1]/rates["old-"+suffix][1]-1
                print("native decode change %", round(100*gain, 2))
                failed |= gain <= 0
            controls.extend(read(root, "nvfp4-vllm") for root in (ROOT, ROOT/"reverse", ROOT/"readout"))
            fresh = read(DATA, "stock")
            controls.append(fresh)
            baseline, _ = check(fresh, native=False)
            print("stock rates", [round(v, 2) for v in baseline])
            for label in ("new-a", "new-b"):
                gains = [round(100*(x/y-1), 2) for x, y in zip(rates[label], baseline, strict=True)]
                print(label, "phase and client change %", gains)
                failed |= min(gains[:2]) <= 0
        for run in controls:
            _, reference = check(run, native=False)
            required = grade(reference)
            print(seed, "stock", len(required), "lost", sorted(required-passed), "gained", sorted(passed-required))
            failed |= bool(required-passed)
    if len(prompts) != 256:
        raise ValueError("repeated prompt")
    if failed:
        raise SystemExit("Combined speed and answer retention gate remains open")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    audit(parser.parse_args().model)
