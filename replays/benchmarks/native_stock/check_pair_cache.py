"""Audit the optional SM120 cache against fresh timings and frozen quality controls."""
import argparse
import json
from pathlib import Path
from statistics import median

from check_grouped_phases import fixture, measure, read
from check_long_prefill import ANCHORS, VERSION, lengths, recipes
from length_panel import prepare

ROOT = ANCHORS.parent / "bf16-pair-cache"
WORKER = "bb4a2c6916d62db3418d76ead7c668919d2cb0f6f0b7eed9808e5c721b5913ef"


def compare(name, baseline, native):
    ref = read(ROOT, f"bf16-vllm-{name}")
    original = read(baseline, f"bf16-vllm-{name}")
    for key in ("version", "engine", "gpu", "concurrency", "files", "input_sha256",
                "multiprocessing", "runtime", "panel", "output_length"):
        if ref.get(key) != original.get(key):
            raise ValueError(f"changed {key} in {name} control")
    if len(ref["trials"]) != 3:
        raise ValueError("incomplete control")
    if name == "group":
        prompts = fixture("native")
    else:
        panel = prepare(ref["files"]["tokenizer.json"])
        prompts = [(row["id"], row["tokens"], None) for row in panel["rows"]]
    trials = [measure(t, prompts, original["trials"][0], "vllm", ref["version"]) for t in ref["trials"]]
    rates = {k: median(t[k] for t in trials) for k in ("prefill", "decode", "wall")}
    return dict(native=native, vllm=rates, gain_pct={k: 100*(native[k]/v-1) for k, v in rates.items()})


def check(model, panel):
    candidate = ROOT, VERSION, WORKER
    chat = ANCHORS.parent / "recipe-pairs"
    mixed = ANCHORS.parent / "length-pairs"
    a = recipes(chat, "bf16", model, panel, flashinfer=True, candidate=candidate)
    b = lengths(mixed, "bf16", candidate=candidate)
    if any(a[k]["changed"] for k in ("choices", "sequence")) or b["native"]["first_difference"]:
        raise ValueError("generated tokens differ")
    return dict(chat=compare("group", chat / "flashinfer", a["native"]),
                mixed=compare("lengths", mixed, b["native"]),
                choices=a["choices"], sequence=a["sequence"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("panel", type=Path)
    args = parser.parse_args()
    result = check(args.model, args.panel)
    print(json.dumps(result, indent=2))
    if any(result[k]["gain_pct"][phase] <= 0 for k in ("chat", "mixed") for phase in ("prefill", "decode")):
        raise SystemExit("expected gains in both phases")
