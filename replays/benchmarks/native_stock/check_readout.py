"""Verify chunked prompt execution before and after the CUDA readout change."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from tokenizers import Tokenizer

from check_staggered import ROOT, audit, mixed_times, read, schedule, schedule_digest

DATA = ROOT.parent/"staggered"/"full-cache"/"readout"
BASE = "7a219ccb6977d1fb239f899ed090acf352dbf84299002b1f43db02373b7d7357"
NEW = "1cfe3eebe55d60332d4efbdae0018b8a2fa39d9d3a42806f44bda2f429b05d6b"


def standalone(folder, mode, panel):
    run = read(folder, mode+"-solo")
    paired = read(folder, mode+"-timing-final")
    keys = ("worker", "device", "tokenizer", "layout", "resident", "slice_ms", "files",
            "gpu", "chunk", "version")
    if (any(run[k] != paired[k] for k in keys) or run["mixed"]
            or run["schedule"] != schedule_digest([[b] for _, b in panel])):
        raise ValueError("different standalone settings")
    elapsed, outputs = [], []
    for i, (trial, case) in enumerate(zip(run["trials"], panel, strict=True), 1):
        row, = trial
        ids, length = case[1]
        times = mixed_times(row, len(ids), run["chunk"], False)
        if (row["id"] != i or len(times) != length or len(row["tokens"]) != length
                or any(t[2] != 1 for t in row["trace"])):
            raise ValueError("invalid standalone stream")
        elapsed.append(times[0]-row["accepted"])
        outputs.append(row["tokens"])
    return median(elapsed)/1000, outputs


def check(mode, model):
    timing = schedule(model, False)
    baseline = None
    for arm in ("base1", "new1", "new2", "base2"):
        worker = NEW if arm.startswith("new") else BASE
        folder = DATA/arm
        metrics, paired = audit(mode, "timing-final", timing, candidate=folder,
                                worker=worker, request_cap=64)
        latency, single = standalone(folder, mode, timing)
        if baseline is None:
            baseline = single, paired
        if (single, paired) != baseline:
            raise ValueError("changed timing outputs")
        print(mode, arm, round(latency, 3), metrics["incoming_ttft_ms"], metrics["ongoing_tokens_per_s"])

    control, reference = audit(mode, "vllm-0", timing)
    default, outputs = audit(mode, "timing-final", timing, candidate=DATA, worker=NEW, bf16_cap=256)
    if outputs != reference:
        raise ValueError("default timing output drift")
    print(mode, "vLLM", control)
    print(mode, "MuxRT", default)
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    stops = {tokenizer.token_to_id(t) for t in ("<|im_end|>", "<|endoftext|>")}
    compare(mode, schedule(model, True), DATA.parent, DATA, stops)
    if mode == "nvfp4":
        from check_rms_holdout import DATA as held_out, inputs
        compare(mode, inputs(model), held_out/"base", DATA/"holdout", stops)


def compare(mode, quality, before, after, stops):
    def answers(folder, worker):
        return audit(mode, "quality-final", quality, candidate=folder, worker=worker, bf16_cap=256)[1]

    old = answers(before, BASE)
    new = answers(after, NEW)
    tails = []
    for i, (a, b) in enumerate(zip(old, new, strict=True)):
        for j, (x, y) in enumerate(zip(a, b, strict=True)):
            if x == y:
                continue
            first = next(k for k, (u, v) in enumerate(zip(x, y, strict=True)) if u != v)
            if stops.isdisjoint(x[:first]):
                raise ValueError(f"changed answer at pair {i}, row {j}, token {first}")
            tails.append((i, j, first))
    print(mode, after.name, len(quality)*2, "identical through stop, tail changes", tails)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("bf16", "nvfp4"))
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    check(args.mode, args.model)
