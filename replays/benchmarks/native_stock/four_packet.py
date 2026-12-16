"""Test a single decode metadata upload in a private worker."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from check_four import ROOT, SEED, four_panel, identity, measure, read, schedule_digest
from check_four_readout import WORKER
from prefill_slice import run
from readout_margin import build

CANDIDATE = "9542a4c348a5e9891856f027a061fc5e454e0d059fbc41590f96db14033152d7"
ORDER = ("old-a", "new-a", "new-b", "old-b")


def transform(source):
    if sha256(source.encode()).hexdigest() != "d69752514deb5c9c8450a22b90c59636dc1f7e022e6bfce81d9387668f217d45":
        raise ValueError("unexpected decoder revision")
    patch = Path(__file__).with_suffix(".patch")
    with TemporaryDirectory() as tmp:
        original = Path(tmp)/"decoder.cuh"
        original.write_text(source)
        modified = subprocess.check_output(["patch", "--silent", "-o", "-", "-i", patch, original], text=True)
    if sha256(modified.encode()).hexdigest() != "80f7c066e4273b7261b9dea84aa6fb477fb2a652996b7256c1b8821de3598104":
        raise ValueError("unexpected private header")
    return modified


def replay(binary, folder, models):
    folder.mkdir()
    build(folder, binary, transform=transform)
    desc = folder/"plugins/qk-norm/plugin.json"
    desc.write_text(desc.read_text().replace("{\n", '{\n  "max_sessions": 4,\n', 1))
    for model in models:
        for label in ORDER:
            worker = binary if label.startswith("old") else folder/"bin/muxrt"
            result = run(model, worker, staggered=True, quality=True, quality_seed=SEED, four=True, slice_ms=0)
            (folder/f"{model.name}-{label}.json").write_text(json.dumps(result)+"\n")


def audit(mode, model):
    panel = four_panel(model, SEED)
    base = read(ROOT, mode+"-native")
    if any(base[k] != v for k, v in identity(model).items()) or base["schedule"] != schedule_digest(panel):
        raise ValueError("changed workload or hardware")
    _, reference, _ = measure(panel, base["trials"], True)
    rates = {}
    for label in ORDER:
        expected = dict(base, worker=WORKER if label.startswith("old") else CANDIDATE)
        result = read(ROOT/"packet", f"{model.name}-{label}")
        if any(result[k] != v for k, v in expected.items() if k != "trials"):
            raise ValueError("changed worker or deployment")
        rates[label], output, width = measure(panel, result["trials"], True)
        if output != reference or width != 16*63:
            raise ValueError("changed token stream or dispatch width")
        print(mode, label, [round(x, 3) for x in rates[label]])
    for suffix in ("a", "b"):
        print(mode, suffix, "decode delta %", round(100*(rates["new-"+suffix][1]/rates["old-"+suffix][1]-1), 4))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("nvfp4", type=Path)
    parser.add_argument("bf16", type=Path)
    parser.add_argument("--build", nargs=2, metavar=("CLI", "FOLDER"), type=Path)
    args = parser.parse_args()
    if args.build:
        replay(*args.build, [args.nvfp4, args.bf16])
    else:
        audit("nvfp4", args.nvfp4)
        audit("bf16", args.bf16)
