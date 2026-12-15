"""Verify paired vocabulary rows under the archived four-way workload."""
from argparse import ArgumentParser
from pathlib import Path

from tokenizers import Tokenizer

from check_four import ROOT, SEED, DIGEST, measure, read
from check_staggered import score
from staggered_panel import four_panel, identity, quality_rows, schedule_digest

FOLDER = ROOT/"readout"
WORKER = "4a795844c9b76249c1d4fe906f00d5c830a930a1e2f6c1c353b54cc9ad284feb"


def audit(mode, model):
    panel = four_panel(model, SEED)
    if schedule_digest(panel) != DIGEST:
        raise ValueError("different burst workload")
    base = read(ROOT, mode+"-native")
    if any(base[k] != v for k, v in identity(model).items()):
        raise ValueError("different model or device")
    _, reference, _ = measure(panel, base["trials"], True)
    tasks = quality_rows(model, quality_seed=SEED)
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))

    def grade(outputs):
        grades, _ = score(tokenizer, *tasks, zip(outputs[::2], outputs[1::2], strict=True))
        return {tasks[j][i]["id"] for j, col in enumerate(grades) for i, ok in enumerate(col) if ok}

    def check(name, folder, native, new=False):
        anchor = dict(base, worker=WORKER) if new else base if native else read(ROOT, mode+"-vllm")
        run = read(folder, name)
        if any(run[k] != v for k, v in anchor.items() if k != "trials"):
            raise ValueError("different deployment "+name)
        rates, output, steps = measure(panel, run["trials"], native)
        if native and (steps != 16*63 or output != reference):
            raise ValueError("changed native streams or decode width")
        print(folder.name, name, [round(v, 2) for v in rates], "correct", len(grade(output)))
        return rates, grade(output)

    if mode == "bf16":
        candidates = [check("bf16-new", FOLDER, True, True)]
    else:
        candidates = []
        for suffix in ("a", "b"):
            old, _ = check("old-"+suffix, FOLDER, True)
            new, passed = check("new-"+suffix, FOLDER, True, True)
            print("decode improvement %", round(100*(new[1]/old[1]-1), 2))
            candidates.append((new, passed))
    controls = [check(mode+"-vllm", folder, False) for folder in (ROOT, ROOT/"reverse")]
    if mode == "nvfp4":
        controls.append(check(mode+"-vllm", FOLDER, False))
    ok = True
    for rates, passed in candidates:
        for stock, required in controls:
            print("phase gains %", [round(100*(v/b-1), 2) for v,b in zip(rates[:2], stock[:2])],
                  "lost", sorted(required-passed), "gained", sorted(passed-required))
            ok &= required <= passed and rates[0] > stock[0] and rates[1] > stock[1]
    return ok


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("bf16", "nvfp4"):
        parser.add_argument(key, type=Path)
    results = [audit(mode, model) for mode, model in vars(parser.parse_args()).items()]
    if not all(results):
        raise SystemExit("Combined four-way speed and quality gate remains open")
