"""Verify two precision-specific controls and the native causal span replay."""
import argparse
import json
from pathlib import Path

from check_long_prefill import ANCHORS, read, recipes
from check_pair_cache import compare
from check_terminal import replay

ROOT = ANCHORS.parent/"span-tiles"
BASE = "ed0d8c296fb62adc9235dec87a417d5adbe4cf4ba2b59ec8eea92f0e045ec53b"
WORKER = "38d794b41089e7315dfef3c705b7979171ab2ed22f8353cf0c5f5c35743c6df1"


def compare_workers(bf16, nvfp4, panel, root, base, worker, version):
    chat = ANCHORS.parent/"recipe-pairs"
    result = {}
    for mode, model, layout, budget in (("bf16", bf16, "gate-cache-36", 11293),
                                        ("nvfp4", nvfp4, "fp4-qkv-gate", 5728)):
        for name in ("group", "choices", "sequence"):
            run = read(root, f"{mode}-native-{name}")
            if run["resident_layout"] != layout or run["device_resident_mib"] != budget:
                raise ValueError("changed projection layout")
        rates = recipes(chat, mode, model, panel, flashinfer=True,
                        candidate=(root, version, worker))
        if rates["choices"]["changed"] or rates["sequence"]["changed"]:
            raise ValueError("quality drift")
        if mode == "bf16":
            result["warm_us"] = replay(root, run["files"]["tokenizer.json"], base, worker)
            latest = compare("group", chat/"flashinfer", rates["native"])
            rates.update(vllm=latest["vllm"], change_pct=latest["gain_pct"])
        result[mode] = rates
    return result


def check(bf16, nvfp4, panel):
    result = compare_workers(bf16, nvfp4, panel, ROOT, BASE, WORKER, "MuxRT 0.2.0-rc40")
    times = []
    for line in (ROOT/"timing.txt").read_text().splitlines():
        a, b, offset, old, new = line.split()
        if not 0 < float(new) < float(old):
            raise ValueError(f"expected a kernel gain for {a}/{b}/{offset}")
        times.append(100*(1-float(new)/float(old)))
    if len(times) != 10:
        raise ValueError("incomplete timing grid")
    return dict(result, kernel_savings_pct=[min(times), max(times)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bf16", "nvfp4", "panel"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(json.dumps(check(**vars(args)), indent=2))
