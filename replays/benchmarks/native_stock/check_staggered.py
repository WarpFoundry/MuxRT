"""Audit staggered timing and scored outputs against same-checkpoint controls."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from tokenizers import Tokenizer

from check_prefill_slice import ROOT, WORKERS, events, read
from staggered_panel import schedule, schedule_digest
import sequence_panel
import warehouse

WORKER = "d603e35340f9a6001b04ae27891721cf063cb8e2dd29c32d94d641b5e1ff7e63"


def mixed_times(row, prompt, cap, incoming):
    times = []
    previous = row["accepted"]
    cached = 0
    for i, (phase, emitted, width, start, end, _, total) in enumerate(row["trace"]):
        if not previous <= start < end or width not in (1, 2):
            raise ValueError("invalid timeline")
        previous = end
        if incoming and not i:
            if (phase, emitted, total) != ("reserve_pages", 0, 0):
                raise ValueError("invalid reservation")
            continue
        if times:
            if (phase, emitted, total) != ("decode", 1, cached+1):
                raise ValueError("invalid decode")
        elif (phase != "prefill" or not cached < total <= min(prompt, cached+cap)
              or emitted != int(total == prompt) or (incoming and width != 2)):
            raise ValueError("invalid mixed prefill")
        cached = total
        if emitted:
            times.append(end)
    return times


def audit(mode, name, panel):
    run = read(ROOT.parent/"staggered", mode+"-"+name)
    ref = read(ROOT.parent/"long-grid", mode+"-stock-vllm")
    quality = name.startswith("quality")
    if any(ref[k] != run[k] for k in ("files", "gpu")):
        raise ValueError("checkpoint or GPU mismatch")
    if "schedule" in run:
        if run["schedule"] != schedule_digest(panel):
            raise ValueError("different arrival panel")
    elif quality or run["prompts"] != [ids for ids, _ in panel[0]]:
        raise ValueError("different prompts")
    stock = "vllm" in name
    mixed = name.endswith("final") or name == "timing-128"
    chunk = 128 if name == "timing-128" else 0
    if stock:
        cap = 2048 if name.endswith("-0") else 320 if name.endswith("-320") else 128
        if (run["version"] != ref["version"] or not run["chunked"]
                or run["cap"] != cap
                or run["runtime"] != dict(ref["runtime"], max_tokens=panel[0][0][1])):
            raise ValueError("different vLLM settings")
    else:
        old = read(ROOT, mode+"-final")
        if (any(run[k] != old[k] for k in ("layout", "resident", "device", "tokenizer"))
                or run["worker"] != (WORKER if mixed else WORKERS["final"])
                or run["slice_ms"] != (16 if name == "native-16" else None)
                or run.get("mixed", False) != mixed or run["chunk"] != chunk):
            raise ValueError("different native settings")
    results = []
    for i, (trial, expected) in enumerate(zip(run["trials"], panel, strict=True)):
        a, b = trial
        if not 105000 <= b["accepted"]-a["accepted"] <= 115000:
            raise ValueError("different arrival time")
        stamps = []
        for j, (row, (ids, length)) in enumerate(zip(trial, expected, strict=True)):
            if stock:
                times = row["times"]
            elif mixed:
                times = mixed_times(row, len(ids), 128 if mode == "bf16" or chunk else 320, j)
            else:
                times = events(row, len(ids), length)
            if (row["id"] != 2*i+j+1 or len(row["tokens"]) != length or len(times) != length
                    or times[0] <= row["accepted"] or any(x >= y for x, y in zip(times, times[1:]))):
                raise ValueError("invalid token stream")
            stamps.append(times)
        x, y = stamps
        if not x[0] < b["accepted"] < x[-1]:
            raise ValueError("no overlap")
        results.append([(y[0]-b["accepted"])/1000, max(q-p for p,q in zip(x, x[1:]))/1000,
                        (len(x)-1)*1e6/(x[-1]-x[0]), (max(x[-1],y[-1])-a["accepted"])/1000])
    keys = ("incoming_ttft_ms", "max_gap_ms", "ongoing_tokens_per_s", "total_ms")
    metrics = {k: round(median(c), 2) for k, c in zip(keys, zip(*results), strict=True)}
    return metrics, [[r["tokens"] for r in t] for t in run["trials"]]


def check(mode, model):
    ref = read(ROOT.parent/"long-grid", mode+"-stock-vllm")
    if sha256((model/"tokenizer.json").read_bytes()).hexdigest() != ref["files"]["tokenizer.json"]:
        raise ValueError("wrong tokenizer")
    panel = schedule(model, False)
    summary = {}
    names = ["vllm-0", "vllm-128", "native-0", "native-16", "timing-final"]
    if mode == "nvfp4":
        names.extend(["timing-128", "vllm-320"])
    for name in names:
        summary[name], outputs = audit(mode, name, panel)
        if name == "vllm-0":
            reference = outputs[0]
        drift = []
        for pair in outputs:
            drift.append([next((k for k, (a, b) in enumerate(zip(ids, ref, strict=True), 1)
                                if a != b), None) for ids, ref in zip(pair, reference, strict=True)])
        if any(any(pair) for pair in drift):
            summary[name+"-first-different-token"] = drift
            if not name.startswith("vllm"):
                raise ValueError(f"native timing output drift in {mode} {name}")

    panel = schedule(model, True)
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    short = sequence_panel.prepare(model, warehouse.PROFILE)["rows"]
    lookup = warehouse.prepare(model)["rows"]*2
    controls = ["quality-final", "quality-vllm-0", "quality-vllm"]
    losses = {}
    if mode == "nvfp4":
        controls.append("quality-vllm-320")
    for name in controls:
        _, pairs = audit(mode, name, panel)
        correct = [[], []]
        answers = [[], []]
        for pair, tasks in zip(pairs, zip(short, lookup, strict=True), strict=True):
            for j, (tokens, task) in enumerate(zip(pair, tasks, strict=True)):
                text = tokenizer.decode(tokens, skip_special_tokens=False)
                answer = text.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip()
                if not j:
                    answer = answer.replace(", ", ",")
                answers[j].append(answer)
                correct[j].append(answer == task["answer"])
        summary[name] = dict(short=sum(correct[0]), lookup=sum(correct[1]))
        if name == "quality-final":
            candidate, native, texts = correct, pairs, answers
            continue
        details = {}
        for j, items in enumerate((short, lookup)):
            lost = [item["id"] for i, item in enumerate(items)
                    if correct[j][i] and not candidate[j][i]]
            gained = [item["id"] for i, item in enumerate(items)
                      if candidate[j][i] and not correct[j][i]]
            if gained:
                details[("short_gained", "lookup_gained")[j]] = gained
            if lost:
                losses.setdefault(name, {})[("short", "lookup")[j]] = lost
        details["different_answers"] = [
            sum(x != y for x, y in zip(a, b, strict=True))
            for a, b in zip(answers, texts, strict=True)]
        details["different_64_token_streams"] = [
            sum(a[j] != b[j] for a, b in zip(pairs, native, strict=True)) for j in range(2)]
        summary[name+"-vs-native"] = details
    summary["items_lost_by_native"] = losses
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for mode in ("bf16", "nvfp4"):
        parser.add_argument(mode, type=Path)
    parser.add_argument("--require-parity", action="store_true",
                        help="fail if any vLLM control passed an item missed by MuxRT")
    args = parser.parse_args()
    report = {mode: check(mode, getattr(args, mode)) for mode in ("bf16", "nvfp4")}
    print(json.dumps(report, indent=2))
    if args.require_parity and any(r["items_lost_by_native"] for r in report.values()):
        raise SystemExit("Accuracy gate failed. See items_lost_by_native.")
