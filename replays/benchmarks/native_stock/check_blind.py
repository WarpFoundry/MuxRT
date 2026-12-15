"""Independent staggered quality and phase audit frozen at fca9ea9a."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from random import Random

from tokenizers import Tokenizer

from check_peer_decode import ROOT as SERIAL
from check_prefill_slice import events
from check_small_validation import DATA, ROOT, PREWEIGHT
from check_staggered import mixed_times, score
from check_serial import read
from staggered_panel import identity, quality_rows, schedule, schedule_digest

FOLDER = DATA/"blind"
SEED = 2082451485
DIGEST = "503a1c9e036534b2290fcd836429fb1fd6628819213283c5e7138bb4acb5eb12"


def frozen_panel(model):
    def prompts(panel):
        return {tuple(ids) for pair in panel for ids, _ in pair}

    used = set().union(*(prompts(schedule(model, True, **options))
                         for options in ({}, {"holdout": True}, {"validation": True})))
    panel = schedule(model, True, quality_seed=SEED)
    new = prompts(panel)
    if (schedule_digest(panel) != DIGEST or len(new) != 64 or used & new
            or any(len(ids)+n > 1024 for pair in panel for ids, n in pair)):
        raise ValueError("validation prompts changed, repeated or too long")
    return panel


def deployment(mode, stock, run, checkpoint):
    if stock:
        base = read(DATA, "vllm") if mode == "small" else read(SERIAL, mode+"-vllm")
    else:
        base = read(ROOT, "preweight-validation" if mode == "small" else mode)
        if run["worker"] != PREWEIGHT or run["mixed"] != (mode != "small"):
            raise ValueError("different binary or scheduler")
    if (run["schedule"] != DIGEST or any(run[k] != v for k, v in checkpoint.items())
            or any(run[k] != v for k, v in base.items() if k not in ("trials", "schedule", "prompts"))):
        raise ValueError("changed deployment or schedule")


def clock_pair(trial, pair, index, cap):
    first, second = trial
    if not 100000 <= second["accepted"]-first["accepted"] <= 120000:
        raise ValueError("different arrival offset")
    stamps = []
    for j, (row, (ids, count)) in enumerate(zip(trial, pair, strict=True)):
        if cap is None:
            times = row["times"]
        elif cap:
            times = mixed_times(row, len(ids), cap, j and len(ids) > cap)
        else:
            times = events(row, len(ids), count)
        if (row["id"] != 2*index+j+1 or count != 64 or len(row["tokens"]) != count
                or len(times) != count or not times[0] > row["accepted"]
                or any(x >= y for x, y in zip(times, times[1:]))):
            raise ValueError("invalid token stream")
        stamps.append(times)
    x, y = stamps
    if not x[0] < second["accepted"] < x[-1]:
        raise ValueError("no overlap")
    if cap is not None:
        a, b = [{t[3] for t in row["trace"] if t[2] == 2} for row in trial]
        if not a or a != b or any((t[2] == 2) != bool(cap) for t in second["trace"] if t[0] == "prefill"):
            raise ValueError("unexpected shared dispatch")
    return y[0]-second["accepted"], x[-1]-x[0]


def summarize(panel, trials, cap):
    pairs = [clock_pair(t, p, i, cap) for i, (t, p) in enumerate(zip(trials, panel, strict=True))]
    ttft, decode = zip(*pairs)
    metrics = (sum(ttft)/len(pairs)/1000, sum(len(p[1][0]) for p in panel)*1e6/sum(ttft),
               len(pairs)*63e6/sum(decode))
    return pairs, metrics


def gains(stock, native):
    rng = Random(SEED)
    for j in range(2):
        samples = []
        for _ in range(3000):
            draw = rng.choices(range(len(stock)), k=len(stock))
            samples.append(sum(stock[i][j] for i in draw)/sum(native[i][j] for i in draw))
        samples.sort()
        yield tuple(round(100*(samples[i]-1), 2) for i in (75, 2924))


def check(mode, model, folders):
    panel = frozen_panel(model)
    checkpoint = identity(model)
    tasks = quality_rows(model, quality_seed=SEED)
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    results = []
    for folder in folders:
        print(folder.name, mode)
        results.append(compare(folder, mode, panel, checkpoint, tasks, tokenizer))
    return results


def retained_and_faster(baseline, actual, required, correct):
    faster = all(a > b for a, b in zip(actual[1:], baseline[1:], strict=True))
    return faster and required <= correct


def compare(folder, mode, panel, checkpoint, tasks, tokenizer):
    runs = []
    for engine in ("vllm", "native"):
        run = read(folder, mode+"-"+engine)
        stock = engine == "vllm"
        deployment(mode, stock, run, checkpoint)
        cap = None if stock else {"small": 0, "bf16": 256, "nvfp4": 320}[mode]
        pairs, metrics = summarize(panel, run["trials"], cap)
        answers = [[r["tokens"] for r in trial] for trial in run["trials"]]
        grades, normalized = score(tokenizer, *tasks, answers)
        passed = {tasks[j][i]["id"] for j, col in enumerate(grades) for i, ok in enumerate(col) if ok}
        counts = Counter(item.split("/")[0] for item in passed)
        print(mode, engine, "TTFT ms, prefill, decode", tuple(round(x, 2) for x in metrics),
              "short and lookup", list(map(sum, grades)), sorted(counts.items()))
        runs.append((pairs, metrics, passed, normalized))
    (ref, baseline, required, expected), (candidate, actual, correct, observed) = runs
    print("different normalized answers", [sum(a != b for a, b in zip(x, y, strict=True))
                                           for x, y in zip(expected, observed, strict=True)])
    print("paired intervals %", list(gains(ref, candidate)), "lost", sorted(required-correct),
          "gained", sorted(correct-required))
    return retained_and_faster(baseline, actual, required, correct), required, correct


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("small", "bf16", "nvfp4"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    both = (FOLDER, FOLDER/"reverse")
    results = [check("small", args.small, (FOLDER,)), check("bf16", args.bf16, both),
               check("nvfp4", args.nvfp4, both)]
    for folder, bf, fp in zip(both, *results[1:], strict=True):
        for engine, base, quant in zip(("vllm", "native"), bf[1:], fp[1:], strict=True):
            print(folder.name, engine, "NVFP4 vs BF16 lost", sorted(base-quant),
                  "gained", sorted(quant-base))
    if not all(ok for group in results for ok, _, _ in group):
        raise SystemExit("Independent validation remains open")
