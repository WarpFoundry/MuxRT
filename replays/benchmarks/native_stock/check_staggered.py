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


def mixed_times(row, prompt, cap, incoming, *, fill=False):
    times = []
    previous = row["accepted"]
    cached = 0
    turns = (prompt + cap - 1) // cap
    base, extra = divmod(prompt, turns)
    for i, (phase, emitted, width, start, end, _, total) in enumerate(row["trace"]):
        if not previous <= start < end or width not in (1, 2):
            raise ValueError("invalid timeline")
        previous = end
        if incoming and not i:
            if (phase, emitted, width, total) != ("reserve_pages", 0, 1, 0):
                raise ValueError("invalid reservation")
            continue
        if times:
            if (phase, emitted, total) != ("decode", 1, cached+1):
                raise ValueError("invalid decode")
        else:
            turn = i - int(incoming)
            expected = min(prompt, cached+cap) if fill else cached + base + int(turn < extra)
            if (phase != "prefill" or turn >= turns or total != expected
                    or emitted != int(total == prompt) or (incoming and width != 2)):
                raise ValueError("invalid mixed prefill")
        cached = total
        if emitted:
            times.append(end)
    return times


def audit(mode, name, panel, *, candidate=None, worker=WORKER, bf16_cap=128, controls=None,
          request_cap=0, fill=False, full_reduction=False, resident=None):
    replacement = name.endswith(("final", "vllm-256"))
    folder = candidate if candidate and replacement else ROOT.parent/"staggered"
    if controls and "vllm" in name:
        folder = controls
    run = read(folder, mode+"-"+name)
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
    chunk = 128 if name == "timing-128" else request_cap if mixed else 0
    if full_reduction and (not stock or mode != "bf16" or not controls):
        raise ValueError("full reduction requires an explicit BF16 control")
    if stock:
        suffix = name.split("vllm")[-1]
        cap = {"-0": 2048, "": 128, "-128": 128, "-256": 256, "-320": 320}[suffix]
        expected = dict(ref["runtime"], max_tokens=panel[0][0][1])
        if full_reduction:
            expected["reduction"] = dict(expected["reduction"], bf16_reduced=False)
        if (run["version"] != ref["version"] or not run["chunked"]
                or run["cap"] != cap
                or run["runtime"] != expected):
            raise ValueError("different vLLM settings")
    else:
        old = read(ROOT, mode+"-final")
        expected_worker = WORKER if mixed else WORKERS["final"]
        if name.endswith("final"):
            expected_worker = worker
        if (any(run[k] != old[k] for k in ("layout", "device", "tokenizer"))
                or run["resident"] != (old["resident"] if resident is None else resident)
                or run["worker"] != expected_worker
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
                cap = chunk or (bf16_cap if mode == "bf16" else 320)
                times = mixed_times(row, len(ids), cap-int(fill), j, fill=fill)
            else:
                times = events(row, len(ids), length)
            if (row["id"] != 2*i+j+1 or len(row["tokens"]) != length or len(times) != length
                    or times[0] <= row["accepted"] or any(x >= y for x, y in zip(times, times[1:]))):
                raise ValueError("invalid token stream")
            stamps.append(times)
        if mixed:
            active = {t[3] for t in a["trace"] if t[0] == "decode" and t[2] == 2}
            if any(t[3] not in active for t in b["trace"] if t[0] == "prefill"):
                raise ValueError("prefill did not share a dispatch with decode")
        x, y = stamps
        if not x[0] < b["accepted"] < x[-1]:
            raise ValueError("no overlap")
        incoming = y[0]-b["accepted"]
        results.append([incoming/1000, len(expected[1][0])*1e6/incoming,
                        max(q-p for p,q in zip(x, x[1:]))/1000,
                        (len(x)-1)*1e6/(x[-1]-x[0]), (max(x[-1],y[-1])-a["accepted"])/1000])
    keys = ("incoming_ttft_ms", "incoming_tokens_per_s", "max_gap_ms", "ongoing_tokens_per_s", "total_ms")
    metrics = {k: round(median(c), 2) for k, c in zip(keys, zip(*results), strict=True)}
    return metrics, [[r["tokens"] for r in t] for t in run["trials"]]


def score(tokenizer, short, lookup, pairs):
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
    return correct, answers


def check(mode, model, **options):
    ref = read(ROOT.parent/"long-grid", mode+"-stock-vllm")
    if sha256((model/"tokenizer.json").read_bytes()).hexdigest() != ref["files"]["tokenizer.json"]:
        raise ValueError("wrong tokenizer")
    panel = schedule(model, False)
    summary = {}
    names = ["vllm-0", "vllm-128", "native-0", "native-16", "timing-final"]
    if mode == "nvfp4":
        names.extend(["timing-128", "vllm-320"])
    if mode == "bf16" and options.get("bf16_cap") == 256:
        names.append("vllm-256")
    for name in names:
        summary[name], outputs = audit(mode, name, panel, **options)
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
    if "vllm-256" in names:
        controls.append("quality-vllm-256")
    cases = [(name, None) for name in controls]
    if mode == "nvfp4":
        fresh = ROOT.parent/"staggered"/"nvfp4-reductions"
        cases.extend((name, fresh) for name in controls if "vllm" in name)
    for name, folder in cases:
        _, pairs = audit(mode, name, panel, controls=folder, **options)
        if folder:
            name += "-fresh"
        correct, answers = score(tokenizer, short, lookup, pairs)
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
    parser.add_argument("--candidate", type=Path, help="directory of replacement *-final.json.gz receipts")
    parser.add_argument("--worker", help="expected SHA256 of the replacement worker")
    parser.add_argument("--bf16-cap", type=int, choices=(128, 256), default=128)
    parser.add_argument("--require-parity", action="store_true",
                        help="fail if any vLLM control passed an item missed by MuxRT")
    args = parser.parse_args()
    if bool(args.candidate) != bool(args.worker) or (not args.candidate and args.bf16_cap != 128):
        parser.error("a replacement needs both --candidate and --worker")
    report = {mode: check(mode, getattr(args, mode), candidate=args.candidate,
                          worker=args.worker or WORKER, bf16_cap=args.bf16_cap)
              for mode in ("bf16", "nvfp4")}
    print(json.dumps(report, indent=2))
    if args.require_parity and any(r["items_lost_by_native"] for r in report.values()):
        raise SystemExit("Accuracy gate failed. See items_lost_by_native.")
