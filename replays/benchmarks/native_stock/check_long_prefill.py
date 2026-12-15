"""Verify rc37 paired panels, terminal-query latency and single-session controls."""
import argparse
import json
from pathlib import Path
from statistics import median

from check_length_pairs import check as lengths
from check_phases import measure
from check_recipe_pairs import ANCHORS, check as recipes, read
from check_vector_decode import tokens
from length_panel import prepare

VERSION = "MuxRT 0.2.0-rc37"
WORKER = "3b44e5fbde8dfd2b0300c44242b15073d8fafd4c98a9fb470deb0b3e4dd7d78c"


def longest(run):
    intervals = []
    for trial in run["trials"]:
        rows = trial[-1]["rows"]
        if [r["inputs"] for r in rows] != [960, 960]:
            raise ValueError("missing longest pair")
        intervals.append(max(r["us"][0] for r in rows)/1000)
    return median(intervals)


def single(root, mode, paired):
    ref = read(ANCHORS.parent/"recipe-pairs"/"flashinfer", mode+"-vllm-group")
    prompts = [(r["id"], r["tokens"], None)
               for r in prepare(paired["files"]["tokenizer.json"])["rows"]]
    stats = {}
    for engine in ("vllm", "native"):
        run = read(root, f"{mode}-{engine}-single")
        if (any(run[k] != paired[k] for k in ("panel", "input_sha256", "gpu", "files", "output_length"))
                or run["concurrency"] != 1 or run["engine"] != engine or len(run["trials"]) != 2):
            raise ValueError("single-session workload changed")
        if engine == "vllm":
            if run["version"] != ref["version"] or run["runtime"] != ref["runtime"]:
                raise ValueError("unexpected vLLM configuration")
            control = run["trials"][0]
        elif run["version"] != VERSION or run["worker"] != WORKER:
            raise ValueError("unexpected native worker")
        for trial in run["trials"]:
            for row in trial:
                tokens(row)
        rates = [measure(t, control, prompts) for t in run["trials"]]
        stats[engine] = {k: median(t[k] for t in rates) for k in rates[0]}
    return stats


def check(root, mode, model, choices):
    candidate = (root, VERSION, WORKER)
    result = dict(chat=recipes(ANCHORS.parent/"recipe-pairs", mode, model, choices,
                               flashinfer=True, candidate=candidate),
                  lengths=lengths(ANCHORS.parent/"length-pairs", mode, candidate=candidate))
    current = read(root, mode+"-native-lengths")
    baseline = read(ANCHORS.parent/"length-pairs", mode+"-vllm-lengths")
    result["longest_ms"] = dict(native=longest(current), vllm=longest(baseline))
    result["single"] = single(root, mode, current)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "bf16", "nvfp4", "choices"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--require-gains", action="store_true")
    args = parser.parse_args()
    stats = {m: check(args.root, m, getattr(args, m), args.choices) for m in ("bf16", "nvfp4")}
    print(json.dumps(stats, indent=2))
    for mode in stats.values():
        if (mode["lengths"]["native"]["first_difference"]
                or any(mode["chat"][k]["changed"] for k in ("choices", "sequence"))):
            raise SystemExit("paired outputs differ")
        if args.require_gains:
            if (mode["longest_ms"]["native"] >= mode["longest_ms"]["vllm"]
                    or any(mode[k]["change_pct"][phase] <= 0 for k in ("chat", "lengths")
                           for phase in ("prefill", "decode"))
                    or any(mode["single"]["native"][k] <= mode["single"]["vllm"][k]
                           for k in ("prompt_tokens_s", "decode_tokens_s"))):
                raise SystemExit("expected gains on all workloads")
