"""Audit long-grid scheduling, rotary pairs and both Qwen3-4B recipes."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median

from check_cache_widths import stats
from check_long_prefill import lengths, longest, measure, prepare, read
from check_pair_cache import compare
from check_short_gate import WORKER as BASE
from check_span_tiles import ANCHORS, compare_workers

ROOT = ANCHORS.parent / "long-grid"
WORKER = "fd7692056b2ca3764c75f072c23bd4f81bc302dfb2f709d3b1416d55b5d805f3"


def timings(name, shapes):
    rows = (ROOT/name).read_text().splitlines()
    for line, shape in zip(rows, shapes, strict=True):
        *dims, old, new = line.split()
        if tuple(map(int, dims)) != shape:
            raise ValueError("unexpected timing case")
        before, after = float(old), float(new)
        if not all(isfinite(t) and t > 0 for t in (before, after)):
            raise ValueError("invalid CUDA timing")
        yield 100*(1-after/before)


def by_length(native, control):
    """Compare medians for each request or pair, retaining duplicate lengths."""
    def phases(entries):
        rows = [entry.get("rows", [entry]) for entry in entries]
        first = [max(r["us"][0] for r in group) for group in rows]
        last = [max(r["us"][-1] for r in group) for group in rows]
        return median(first), median(end-start for start, end in zip(first, last))

    results = []
    for batch, ref in zip(zip(*native["trials"], strict=True), zip(*control["trials"], strict=True), strict=True):
        prompt = [row["inputs"] for row in batch[0].get("rows", [batch[0]])]
        gains = [100*(b/a-1) for a, b in zip(phases(batch), phases(ref))]
        results.append(dict(inputs=prompt, prefill_pct=gains[0], decode_pct=gains[1],
                            first_ms=dict(native=phases(batch)[0]/1000, vllm=phases(ref)[0]/1000)))
    return results


def length_rates(mode):
    folder = ANCHORS.parent / "length-pairs"
    version = "MuxRT 0.2.0-rc41"
    mixed = lengths(folder, mode, candidate=(ROOT, version, WORKER))
    if mixed["native"]["first_difference"]:
        raise ValueError("mixed continuations differ")
    control = folder
    if mode == "bf16":
        control = ANCHORS.parent / "bf16-pair-cache"
        latest = compare("lengths", folder, mixed["native"])
        mixed.update(vllm=latest["vllm"], change_pct=latest["gain_pct"])
    paired = read(ROOT, mode+"-native-lengths")
    single = read(ROOT, mode+"-native-single")
    chat = read(ROOT, mode+"-native-group")
    for run in (paired, single):
        if any(run[k] != chat[k] for k in ("worker", "version", "engine", "device_resident_mib",
                                           "resident_layout", "plugin_sha256")):
            raise ValueError("changed native plan")
    source = "bf16-cache-widths" if mode == "bf16" else "long-prefill"
    ref = read(ANCHORS.parent/source, mode+"-vllm-single")
    anchor = read(ANCHORS.parent/"recipe-pairs"/"flashinfer", mode+"-vllm-group")
    if (len(ref["trials"]) != (3 if mode == "bf16" else 2)
            or any(ref[k] != anchor[k] for k in ("version", "engine", "runtime"))):
        raise ValueError("changed single-session control")
    for run in (single, ref):
        if run["concurrency"] != 1 or any(run[k] != paired[k] for k in (
                "files", "gpu", "input_sha256", "panel", "output_length")):
            raise ValueError("changed single-session panel")
    prompts = [(r["id"], r["tokens"], None) for r in prepare(ref["files"]["tokenizer.json"])["rows"]]
    native = stats(single, ref["trials"][0], prompts, True)
    values = [measure(t, ref["trials"][0], prompts) for t in ref["trials"]]
    reference = {key: median(t[field] for t in values) for key, field in
                 (("prefill", "prompt_tokens_s"), ("decode", "decode_tokens_s"), ("wall", "wall_tokens_s"))}
    paired_ref = read(control, mode+"-vllm-lengths")
    chat_source = "bf16-pair-cache" if mode == "bf16" else "recipe-pairs/flashinfer"
    chat_ref = read(ANCHORS.parent/chat_source, mode+"-vllm-group")
    return dict(mixed=mixed, longest_ms=dict(native=longest(paired), vllm=longest(paired_ref)),
                by_length=dict(chat=by_length(chat, chat_ref), single=by_length(single, ref),
                               paired=by_length(paired, paired_ref)),
                single=dict(native=native, vllm=reference,
                            change_pct={k: 100*(v/reference[k]-1) for k,v in native.items()}))


def check(bf16, nvfp4, panel):
    result = compare_workers(bf16, nvfp4, panel, ROOT, BASE, WORKER, "MuxRT 0.2.0-rc41")
    for mode in ("bf16", "nvfp4"):
        result[mode].update(length_rates(mode))
    shapes = [(n, 0, 0) for n in (240, 241, 256, 511, 512, 513, 768, 960)]
    shapes += [(16, 960, 0), (960, 16, 0), (375, 384, 0), (384, 384, 256),
               (156, 157, 0), (65, 81, 0), (207, 192, 0), (128, 128, 0), (1, 95, 0),
               (511, 513, 0), (960, 960, 0), (64, 80, 255), (255, 256, 513), (128, 122, 768)]
    groups = {"interleaved": [], "unchanged": [],
              "rotary": list(timings("rotary.txt", [(n,) for n in (16,96,156,256,313,512,768,960,1920)]))}
    for (a, b, _), change in zip(shapes, timings("attention.txt", shapes), strict=True):
        tiles = (a+15)//16 + (b+15)//16
        groups["interleaved" if tiles >= (48 if b else 16) else "unchanged"].append(change)
    result["cuda_savings_pct"] = {k: [len(v), min(v), max(v)] for k, v in groups.items()}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bf16", "nvfp4", "panel"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--require-gains", action="store_true",
                        help="require prefill and decode gains on all six aggregate profiles")
    parser.add_argument("--require-each", action="store_true",
                        help="also check each individual request or pair at its median")
    args = parser.parse_args()
    report = check(args.bf16, args.nvfp4, args.panel)
    print(json.dumps(report, indent=2))
    if args.require_gains or args.require_each:
        for mode in ("bf16", "nvfp4"):
            rates = report[mode]
            for name, profile in (("chat", rates), ("mixed", rates["mixed"]), ("single", rates["single"])):
                for phase in ("prefill", "decode"):
                    if not profile["change_pct"][phase] > 0:
                        raise SystemExit(f"{mode} {name} {phase} did not improve")
            if args.require_each:
                for name, samples in rates["by_length"].items():
                    for i, row in enumerate(samples):
                        if not (row["prefill_pct"] > 0 and row["decode_pct"] > 0):
                            raise SystemExit(f"{mode} {name} sample {i} missed a phase gain")
