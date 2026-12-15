"""Verify the NVFP4 mixed attention route and guard unchanged BF16 outputs."""
from argparse import ArgumentParser
from pathlib import Path

from check_dual_plan import ROOT, evaluate, read, reference, timing
from check_peer_attention import FOLDER, quality

NATIVE = FOLDER/"native"
REVERSE = "80d717dc78dfd695d19e5382e5d7ea2690929b4754c972feadb172d8981aae8d"
WORKER = "b0d3c73c5b6f4be4dc0a8ff2d8ca98ea803c19eb88c9695fe7a80e6a6047eaca"


def tokens(folder, name):
    return [[row["tokens"] for row in trial] for trial in read(folder, name)["trials"]]


def check(mode, model):
    serial, expected = reference(mode, model)
    for mixed in (False, True):
        path = Path() if mixed else Path("default")
        changed, _ = evaluate(mode, serial, expected, "", WORKER, mixed, NATIVE/path)
        if mode == "bf16" and tokens(NATIVE/path, mode) != tokens(ROOT/"native"/path, mode):
            raise ValueError("BF16 peer outputs changed")
        if changed and (not mixed or mode == "nvfp4"):
            raise ValueError("peer generation diverged")
    if mode == "nvfp4":
        changed, _ = evaluate(mode, serial, expected, "reverse", REVERSE, True, NATIVE)
        if changed:
            raise ValueError("mixed generation changed after reversing row order")
    if not timing(mode, model, NATIVE, WORKER):
        raise ValueError("mixed timing tokens or performance regressed")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bf16", type=Path)
    parser.add_argument("nvfp4", type=Path)
    args = parser.parse_args()
    check("bf16", args.bf16)
    check("nvfp4", args.nvfp4)
    for path in (Path(), Path("holdout")):
        if tokens(NATIVE/path, "nvfp4-quality-final") != tokens(FOLDER/path, "nvfp4-quality-final"):
            raise ValueError("quality generation changed relative to probe")
    if not quality(args.nvfp4, NATIVE, WORKER):
        raise SystemExit("NVFP4 quality retention remains open")
