"""Verify rc38 layout selection, grouped output stability and BF16 performance."""
from argparse import ArgumentParser
import json
from pathlib import Path

from check_long_prefill import ANCHORS, recipes, read
from check_pair_cache import compare

ROOT = ANCHORS.parent / "auto-residency"
VERSION = "MuxRT 0.2.0-rc38"
WORKER = "bba10e79e41ac0654e651f5ac909945f852f3e491f9eb2f6a8abf1ae732b7347"


def check(model, panel):
    receipt = json.loads((ROOT/"co-resident.json").read_text())
    full, half, fp = ["gate-cache-36", 11293, 16], ["gate-cache-18", 9997, 16], [None, 4462, 16]
    if (receipt["version"] != VERSION or receipt["worker"] != WORKER
            or receipt["isolated"] != {"Qwen3-4B": full, "Qwen3-4B-NVFP4": fp}
            or receipt["mixed"] != {"Qwen3-4B": half, "Qwen3-4B-NVFP4": fp}):
        raise ValueError("unexpected layout selection")
    rows = receipt["tokens"]
    if (len(rows) != 4 or rows[:2] != rows[2:] or any(len(pair) != 2 for pair in rows)
            or any(len(seq) != 16 for pair in rows for seq in pair)):
        raise ValueError("inconsistent alternating grouped requests")
    for name in ("group", "sequence", "choices"):
        run = read(ROOT, "bf16-native-"+name)
        if run["resident_layout"] != full[0] or run["device_resident_mib"] != full[1]:
            raise ValueError("incorrect auto-selected cache")
    control = ANCHORS.parent / "recipe-pairs"
    result = recipes(control, "bf16", model, panel, flashinfer=True, candidate=(ROOT, VERSION, WORKER))
    if any(result[key]["changed"] for key in ("choices", "sequence")):
        raise ValueError("quality drift")
    # Require the timing and quality panel continuations to agree with
    # recipe-pairs, then compare rates with the newer BF16 paired control.
    timing = compare("group", control/"flashinfer", result["native"])
    result.update(vllm=timing["vllm"], change_pct=timing["gain_pct"])
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("panel", type=Path)
    args = parser.parse_args()
    report = check(args.model, args.panel)
    print(json.dumps(report, indent=2))
    if any(report["change_pct"][k] <= 0 for k in ("prefill", "decode")):
        raise SystemExit("expected gains on both phases")
