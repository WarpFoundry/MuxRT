"""Audit disjoint Qwen3-0.6B paired prompts, prefill and ongoing decode."""
from argparse import ArgumentParser
from pathlib import Path

from tokenizers import Tokenizer

from check_mixed_native import NATIVE, evaluate, reference
from check_prefill_slice import events
from check_small_residual import WORKERS
from check_small_window import (CURRENT, DATA, identity, load, measure, quality_rows,
                                rates, schedule, schedule_digest, score, serial_panel, tokens)

ROOT = DATA/"validation"
DUAL = "96665771f7c38e0f2c705de4af13d56e2dcf95b58a5c9f6288b8106931844b80"
ADAPTIVE = "60061ec661a46be9f9a922ecb20d3437fecba72c7741302e33835e2c844b8f49"
DOWN = "6abf827e71e6e52ec77decb6a08d2d876f46f3e3c7d1c8965af4d8dcf4617671"
PREWEIGHT = "122d889f91a3a5fa00f696eb02a03bf14c6ff8cfd0bb2e623fab3d8dfe213a26"
DIGEST = "5baaa8b64b86e77e484708d84e2df8e8c237a76580c45be66a425fe8a943ca65"


def verify_inputs(model):
    def prompts(panel):
        return {tuple(ids) for pair in panel for ids, _ in pair}

    panel = schedule(model, True, validation=True)
    previous = prompts(schedule(model, True)) | prompts(schedule(model, True, holdout=True))
    if (schedule_digest(panel) != DIGEST or len(prompts(panel)) != 64
            or prompts(panel) & previous or any(len(ids)+n > 1024 for pair in panel for ids, n in pair)):
        raise ValueError("changed, repeated or oversized validation prompt")


def throughput(panel, trials, stock):
    incoming = elapsed = ongoing = shared = 0
    for trial, pair in zip(trials, panel, strict=True):
        for j, (row, (ids, length)) in enumerate(zip(trial, pair, strict=True)):
            times = row["times"] if stock else events(row, len(ids), length)
            if (len(times) != length or times[0] <= row["accepted"]
                    or any(x >= y for x, y in zip(times, times[1:]))):
                raise ValueError("invalid token timeline")
            if not j:
                if not times[0] < trial[1]["accepted"] < times[-1]:
                    raise ValueError("no overlap")
                ongoing += times[-1]-times[0]
            else:
                incoming += len(ids)
                elapsed += times[0]-row["accepted"]
        if not stock:
            starts = [{s[3] for s in row["trace"] if s[0] == "decode" and s[2] == 2}
                      for row in trial]
            if not starts[0] or starts[0] != starts[1]:
                raise ValueError("missing paired decode")
            shared += len(starts[0])
    return (round(incoming*1e6/elapsed, 2), round(63*len(panel)*1e6/ongoing, 2)), shared, round(elapsed/len(panel)/1000, 3)


def compare(model, checkpoint, tok, label):
    new = label == "validation"
    opts = dict(holdout=label == "holdout", validation=new)
    panel = schedule(model, True, **opts)
    tasks = quality_rows(model, **opts)
    runs = {}
    for engine, worker in (("vllm", None), ("round", WORKERS["round"]), ("final", CURRENT)):
        folder = ROOT if new else DATA/"residual"/"round" if engine == "round" else DATA
        name = engine if new else ("vllm" if not worker else "final")+"-"+label
        runs[engine] = load(name, panel, checkpoint, folder=folder, worker=worker)
    if new:
        runs["vllm-nojit"] = load("vllm-nojit", panel, checkpoint, folder=ROOT)
    for name, worker in (("dual", DUAL), ("adaptive", ADAPTIVE),
                         ("down", DOWN), ("preweight", PREWEIGHT)):
        runs[name] = load(name+"-"+label, panel, checkpoint, folder=ROOT, worker=worker)
    required = set()
    baseline = None
    success = True
    for name, run in runs.items():
        speed, shared, ttft = throughput(panel, run["trials"], name.startswith("vllm"))
        answers = [[row["tokens"] for row in pair] for pair in run["trials"]]
        grades, _ = score(tok, *tasks, answers)
        passed = {(j, i) for j, col in enumerate(grades) for i, ok in enumerate(col) if ok}
        if name == "vllm":
            baseline = speed
            required.update(passed)
        if name == "round":
            required.update(passed)
        lost = [tasks[j][i]["id"] for j, i in sorted(required-passed)]
        print(label, name, speed, "mean TTFT ms", ttft, "shared steps", shared, "correct", len(passed), "lost", lost)
        if name == "preweight":
            success = not lost and all(x > y for x, y in zip(speed, baseline, strict=True))
    return success


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("model", "bf16", "nvfp4"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    model = args.model
    verify_inputs(model)
    checkpoint = identity(model)
    tok = Tokenizer.from_file(str(model/"tokenizer.json"))
    results = [compare(model, checkpoint, tok, name) for name in ("quality", "holdout", "validation")]
    panel = serial_panel(checkpoint["files"]["tokenizer.json"])
    run = load("dual-serial", panel, checkpoint, folder=ROOT, worker=DUAL)
    print("serial", rates(measure(panel, run, True)))
    if tokens(ROOT, "dual-serial") != tokens(DATA/"residual"/"round", "final"):
        raise ValueError("serial output changed")
    for suffix in ("", "2"):
        candidate = load("preweight-serial"+suffix, panel, checkpoint, folder=ROOT, worker=PREWEIGHT)
        baseline = load("vllm"+suffix, panel, checkpoint)
        actual, target = rates(measure(panel, candidate, True)), rates(measure(panel, baseline, False))
        print("serial preweight", actual, "vLLM", target)
        results.append(all(x > y for x, y in zip(actual, target, strict=True)))
    if tokens(ROOT, "preweight-serial") != tokens(ROOT, "preweight-serial2"):
        raise ValueError("different serial output on repeat")
    for mode in ("bf16", "nvfp4"):
        serial, expected = reference(mode, getattr(args, mode))
        evaluate(mode, serial, expected, "", PREWEIGHT, True, ROOT)
        if tokens(ROOT, mode) != tokens(NATIVE, mode):
            raise ValueError("4B paired outputs changed")
    if not all(results):
        raise SystemExit("Paired timing or quality retention remains open")
