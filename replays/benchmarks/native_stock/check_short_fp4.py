"""Audit short NVFP4 projection routes, service rates and all six quality controls."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from tokenizers import Tokenizer

from check_full_post import WORKER as PREVIOUS, serial_rates
from check_nvfp4_reductions import BASE, CACHE, fingerprint
from check_rms_holdout import DATA as HOLDOUT, verify_profile
from check_serial import DATA, GRANTS, check_configuration, identity, read, serial_panel
from check_staggered import audit, schedule, score
from staggered_panel import quality_rows
from tail_replay import short_prompts

ROOT = DATA/"serial"
RESULT = ROOT/"packed"
NEW = "10ff3cbab0c3561bd8091dee227e4d0465793c65033ba0da52e58b2d505fa621"
PROBE = "c8fb3890b4459e650c11ce4a9e25fee12f33d15932b4c7a8f9f08b85819a767f"


def projections(live, runs):
    old = read(ROOT, "nvfp4-native")
    if any(live[k] != old[k] for k in ("files", "gpu")):
        raise ValueError("different NVFP4 checkpoint or device")
    sizes = [list(map(len, group)) for group in short_prompts(old["tokenizer"])]
    expected = [[sum(group), rows] for group in sizes if len(group) < sum(group) <= 8
                for _ in range(36) for rows in (6144, 19456)]
    if live["products"] != expected*7:
        raise ValueError("incomplete live cuBLASLt comparison")
    print("matched projection elements", sum(n*d for n, d in live["products"]))
    samples = {key: [[], [], [], []] for key in (PREVIOUS, NEW)}
    outputs = None
    for run, worker in zip([live["control"], *runs], (PROBE, PREVIOUS, NEW, NEW, PREVIOUS), strict=True):
        if (run["worker"] != worker or len(run["trials"]) != 7
                or any(run[k] != old[k] for k in ("layout", "plugin", "bf16_reduction"))):
            raise ValueError("different projection arm")
        for i, trial in enumerate(run["trials"]):
            totals, tokens = [0]*4, []
            for (shape, ids, elapsed), group in zip(trial, sizes, strict=True):
                if shape != group or len(ids) != len(group) or elapsed <= 0:
                    raise ValueError("invalid short prompt")
                tokens.append(ids)
                if sum(group) > len(group):
                    totals[2*int(sum(group) > 8)+len(group)-1] += elapsed
            if outputs is None:
                outputs = tokens
            if tokens != outputs:
                raise ValueError("changed first tokens")
            if i and worker != PROBE:
                for values, total in zip(samples[worker], totals):
                    values.append(total)
    for i, (old, new) in enumerate(zip(samples[PREVIOUS], samples[NEW])):
        a, b = median(old), median(new)
        print("median ms", a/1000, b/1000, "reduction %", round(100*(1-b/a), 2))
        if i < 2 and b >= a:
            raise ValueError("short prompt gain missing")


def verify(model):
    old = read(ROOT, "nvfp4-native")
    new = read(RESULT, "nvfp4-serial")
    stock = read(ROOT, "nvfp4-vllm")
    if identity(model)["files"] != old["files"]:
        raise ValueError("different model")
    if new["worker"] != NEW or any(new[k] != old[k] for k in old if k not in ("trials", "worker")):
        raise ValueError("different serial configuration")
    panel = serial_panel(old["tokenizer"])
    check_configuration("nvfp4", panel, old, stock)
    serial_rates(panel, new, stock)
    missed = set()
    for quality, held in ((False, False), (True, False), (True, True)):
        panel = schedule(model, quality, holdout=held)
        path = Path("holdout") if held else Path()
        name = "quality-final" if quality else "timing-final"
        before, after = [read(d/path, "nvfp4-"+name) for d in (DATA, RESULT)]
        if any(after[k] != before[k] for k in before if k not in ("trials", "worker")):
            raise ValueError("changed mixed profile")
        perf, tokens = audit("nvfp4", name, panel, candidate=RESULT/path, worker=NEW, resident=GRANTS["nvfp4"])
        if tokens != [[r["tokens"] for r in pair] for pair in before["trials"]]:
            raise ValueError("prior NVFP4 stream changed")
        if not quality:
            ref, target = audit("nvfp4", "vllm-0", panel)
            print("mixed", perf, ref)
            if tokens != target or any(perf[k] <= ref[k] for k in ("incoming_tokens_per_s", "ongoing_tokens_per_s")):
                raise ValueError("timing comparison failed")
            continue
        tasks = quality_rows(model, holdout=held)
        tok = Tokenizer.from_file(str(model/"tokenizer.json"))
        correct = score(tok, *tasks, tokens)[0]
        print("holdout" if held else "original", list(map(sum, correct)))
        for profile, folder in (("original", BASE), ("fresh", CACHE)):
            for cap, suffix in ((0, "-0"), (128, ""), (320, "-320")):
                name = "quality-vllm"+suffix
                if held:
                    verify_profile(HOLDOUT, profile, cap, name)
                else:
                    fingerprint(folder, profile, cap, name)
                _, expected = audit("nvfp4", name, panel, controls=HOLDOUT/profile if held else folder)
                grades = score(tok, *tasks, expected)[0]
                lost = {item["id"] for j, column in enumerate(tasks) for i, item in enumerate(column)
                        if grades[j][i] and not correct[j][i]}
                print(profile, cap, list(map(sum, grades)), "lost", sorted(lost))
                missed.update(lost)
    return missed


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    projections(read(RESULT, "live"), read(RESULT, "ab"))
    misses = verify(args.model)
    if misses:
        raise SystemExit(f"NVFP4 retention failed: {sorted(misses)}")
