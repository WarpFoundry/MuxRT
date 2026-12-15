"""Check independent NVFP4 answers against all six frozen vLLM controls."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from tokenizers import Tokenizer

from check_nvfp4_reductions import CACHE
from check_rms_oracle import BASE, FOLDER, TRIAL
from check_staggered import audit, schedule, score
from staggered_panel import quality_rows, schedule_digest

PANEL = "c1ae96470c0e8fdcbfd1c1a7b50184ce763b3f5249141f85281c960b8191ed90"
ANSWERS = "bb0712daefe35bb1c9f8e77f046689e0600aeea0df1dc2b048ce7973c757bbde"
DATA = FOLDER/"holdout"
WORKERS = {"base": BASE, "trial": TRIAL}


def verify_profile(folder, arm, cap, name):
    # A cache key alone cannot identify the actual compiled reductions.
    profile = f"{arm}-{cap}.json"
    expected = json.loads((CACHE/profile).read_text())
    saved = json.loads((folder/profile).read_text())
    receipt = folder/arm/f"nvfp4-{name}.json.gz"
    expected["run_sha256"] = sha256(gzip.decompress(receipt.read_bytes())).hexdigest()
    if saved != expected:
        raise ValueError(f"wrong replay or compilation artifact for {arm} at {cap}")


def inputs(model):
    panel = schedule(model, True, holdout=True)
    seen = {tuple(ids) for pair in schedule(model, True) for ids, _ in pair}
    new = {tuple(ids) for pair in panel for ids, _ in pair}
    if schedule_digest(panel) != PANEL or len(new) != 64 or new & seen:
        raise ValueError("holdout changed or contains reused inputs")
    return panel


def evaluate(model, folder=DATA, workers=WORKERS):
    panel = inputs(model)
    tasks = quality_rows(model, holdout=True)
    answers = [[(r["id"], r["answer"]) for r in column] for column in tasks]
    if sha256(json.dumps(answers).encode()).hexdigest() != ANSWERS:
        raise ValueError("holdout answer key changed")
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    passed = {}
    report = {}
    for arm in ("original", "fresh"):
        for cap, name in ((0, "quality-vllm-0"), (128, "quality-vllm"), (320, "quality-vllm-320")):
            verify_profile(folder, arm, cap, name)
            _, pairs = audit("nvfp4", name, panel, controls=folder/arm)
            passed[f"{arm}-{cap}"], _ = score(tokenizer, *tasks, pairs)
    controls = list(passed)
    for label, worker in workers.items():
        _, pairs = audit("nvfp4", "quality-final", panel, candidate=folder/label, worker=worker)
        passed[label], _ = score(tokenizer, *tasks, pairs)
    for label, correct in passed.items():
        report[label] = dict(short=sum(correct[0]), lookup=sum(correct[1]))
        if label in workers:
            losses = {}
            for ref in controls:
                missed = [item["id"] for j, items in enumerate(tasks)
                          for i, item in enumerate(items) if passed[ref][j][i] and not correct[j][i]]
                if missed:
                    losses[ref] = missed
            report[label]["missed"] = losses
            for change, direction in (("lost", False), ("gained", True)):
                report[label][change+"_vs_base"] = [
                    item["id"] for j, items in enumerate(tasks) for i, item in enumerate(items)
                    if correct[j][i] == direction and passed["base"][j][i] != direction]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--require-parity", choices=WORKERS)
    args = parser.parse_args()
    report = evaluate(args.model)
    print(json.dumps(report, indent=2))
    if args.require_parity and report[args.require_parity]["missed"]:
        raise SystemExit("missed a held-out item solved by a control")
