"""Audit SM120 NVFP4 resident layout selection and numerical parity."""
from argparse import ArgumentParser
import json
from pathlib import Path

from check_decode_rms import check as verify
from check_decode_turns import WORKER as BASE, VERSION, sustained
from check_long_prefill import ANCHORS

ROOT = ANCHORS.parent / "nvfp4-tiles"
WORKER = "3e283728a6bb6222ac03712cc162d59e81109c178c27e3d36137ab50a817f742"


def check(model, panel):
    receipt = json.loads((ROOT/"co-resident.json").read_text())
    bf, fp = "Qwen3-4B", "Qwen3-4B-NVFP4"
    full = ["fp4-qkv-gate", 5728, 16]
    if (receipt["version"] != VERSION or receipt["worker"] != WORKER
            or receipt["isolated"] != {bf: ["gate-cache-36", 11293, 16], fp: full}
            or receipt["mixed"] != {bf: ["gate-cache-18", 9997, 16], fp: ["fp4-qkv", 4766, 16]}):
        raise ValueError("unexpected resident layout")
    rows = receipt["tokens"]
    if (len(rows) != 4 or rows[:2] != rows[2:] or any(len(pair) != 2 for pair in rows)
            or any(len(seq) != 16 for pair in rows for seq in pair)):
        raise ValueError("changed mixed outputs")
    results = verify(model, panel, candidate=(ROOT, VERSION, WORKER), layout=full[0], resident=full[1])
    results["sustained"] = sustained(ROOT, BASE, WORKER)
    return results


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("panel", type=Path)
    args = parser.parse_args()
    results = check(args.model, args.panel)
    print(json.dumps(results, indent=2))
    if any(results[name]["change_pct"][phase] <= 0
           for name in ("single", "chat", "mixed") for phase in ("prefill", "decode")):
        raise SystemExit("expected both phases to improve")
