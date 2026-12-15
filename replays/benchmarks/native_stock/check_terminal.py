"""Check terminal BF16 work against unchanged native and vLLM controls."""
import argparse
import json
from pathlib import Path
from statistics import median

from check_cache_widths import ROOT as CACHE, stats
from check_long_prefill import ANCHORS, measure, prepare, read, recipes
from check_pair_cache import compare
from phase_bench import file_digest_ids
from tail_replay import prompts

ROOT = ANCHORS.parent / "bf16-terminal"
BASE = "6665ebc2c029f088eb2d148232d0e5473badfdc37e9c39c45d4c6a1322cc9d3f"
WORKER = "5f353a662dcb321a60aa8a0a20d43370277ad2e06ef5fbcb01cda1bbf41378c5"
VERSION = "MuxRT 0.2.0-rc39"


def replay(root, tokenizer, base=BASE, candidate=WORKER):
    runs = json.loads((root/"tails.json").read_text())
    shapes = [list(map(len, pair)) for pair in prompts(tokenizer)]
    paired = read(ANCHORS.parent/"bf16-pair-cache", "bf16-vllm-group")
    single = read(CACHE, "bf16-vllm-single")
    first = [[r["tokens"][0] for r in pair["rows"]] for pair in paired["trials"][0]]
    first.extend([r["tokens"][0]] for r in single["trials"][0] if r["inputs"] >= 511)
    times = {2: [[], []], 1: [[], []]}
    for run, worker in zip(runs, (base, candidate, candidate, base), strict=True):
        if run["layout"] != "gate-cache-36" or run["worker"] != worker or len(run["trials"]) != 7:
            raise ValueError("unexpected build, layout or trial count")
        for index, trial in enumerate(run["trials"]):
            if [r[0] for r in trial] != shapes or [r[1] for r in trial] != first:
                raise ValueError("changed lengths or tokens")
            if any(len(ids) != len(lengths) or us <= 0 for lengths, ids, us in trial):
                raise ValueError("incomplete sample")
            if index:
                for width, arms in times.items():
                    arms[worker == candidate].append(sum(t for shape, _, t in trial if len(shape) == width))
    return {width: list(map(median, arms)) for width, arms in times.items()}


def check(model, panel, fp4):
    chat = ANCHORS.parent/"recipe-pairs"
    result = recipes(chat, "bf16", model, panel, flashinfer=True, candidate=(ROOT, VERSION, WORKER))
    if result["choices"]["changed"] or result["sequence"]["changed"]:
        raise ValueError("quality drift")
    for name in ("group", "choices", "sequence", "single"):
        run = read(ROOT, "bf16-native-"+name)
        if (run["worker"] != WORKER or run["version"] != VERSION or run["engine"] != "native"
                or run["device_resident_mib"] != 11293 or run["resident_layout"] != "gate-cache-36"):
            raise ValueError("unexpected worker or reservation")
    run = read(ROOT, "bf16-native-single")
    control = read(CACHE, "bf16-vllm-single")
    paired_control = read(ANCHORS.parent/"bf16-pair-cache", "bf16-vllm-group")
    if any(control[k] != paired_control[k] for k in ("runtime", "files", "version", "gpu")):
        raise ValueError("reference engines differ")
    if any(run[k] != control[k] for k in ("files", "panel", "gpu", "output_length", "concurrency", "input_sha256")):
        raise ValueError("single-session configuration changed")
    tokenizer = control["files"]["tokenizer.json"]
    items = [(r["id"], r["tokens"], None) for r in prepare(tokenizer)["rows"]]
    if file_digest_ids(items) != control["input_sha256"] or len(run["trials"]) != 2:
        raise ValueError("unexpected single-session workload")
    ref = control["trials"][0]
    values = [measure(t, ref, items) for t in run["trials"]]
    single = dict(prefill=median(v["prompt_tokens_s"] for v in values),
                  decode=median(v["decode_tokens_s"] for v in values))
    quantized = recipes(chat, "nvfp4", fp4, panel, flashinfer=True, candidate=(ROOT, VERSION, WORKER))
    for name in ("group", "choices", "sequence"):
        sample = read(ROOT, "nvfp4-native-"+name)
        if sample["device_resident_mib"] != 4462 or sample["plugin_sha256"] != run["plugin_sha256"]:
            raise ValueError("NVFP4 reservation or plugin changed")
    if quantized["choices"]["changed"] or quantized["sequence"]["changed"]:
        raise ValueError("NVFP4 quality drift")
    return dict(nvfp4=quantized, paired=compare("group", chat/"flashinfer", result["native"]),
                single=dict(native=single, vllm=stats(control, ref, items, True)),
                choices=result["choices"], sequence=result["sequence"],
                prefill_us=replay(ROOT, tokenizer))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("fp4", type=Path)
    args = parser.parse_args()
    results = check(args.model, args.panel, args.fp4)
    print(json.dumps(results, indent=2))
    for case in ("paired", "single", "nvfp4"):
        for phase in ("prefill", "decode"):
            if results[case]["native"][phase] <= results[case]["vllm"][phase]:
                raise SystemExit(f"no gain for {case} {phase}")
