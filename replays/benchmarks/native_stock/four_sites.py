"""Restore one family of cached FP4 projection choices at a time in private copies."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from four_groups import run

SITES = {"attention": (2048,), "down": (4864,), "both": (2048, 4864)}


def choices(root):
    entries = {}
    for path in root.glob("**/entries/*.json"):
        item = json.loads(path.read_bytes())
        if item["runner"] != "CutlassFp4GemmRunner":
            continue
        shapes = item["key_fields"]["__tuple__"][2]["__tuple__"]
        m, packed = shapes[0]["__tuple__"]
        k, n = shapes[1]["__tuple__"]
        if k != packed or (m, k, n) in entries:
            raise ValueError("unexpected or ambiguous FP4 cache key")
        entries[m, k, n] = (path.relative_to(root), item["tactic"])
    if not entries:
        raise ValueError("missing FP4 entries")
    return entries


def prepare(source, dest, arm):
    baseline = source/"cache-restricted"
    tuned = source/"cache-control"
    before, after = choices(baseline), choices(tuned)
    if before.keys() != after.keys():
        raise ValueError("different projection shapes")
    shutil.copytree(baseline, dest)
    swaps = []
    for shape, (path, old) in sorted(before.items()):
        m, packed, n = shape
        other, new = after[shape]
        if other != path:
            raise ValueError("different tuning keys")
        if packed in SITES[arm] and n == 2560 and old != new:
            shutil.copyfile(tuned/path, dest/path)
            swaps.append([m, packed, n, old, new])
    return swaps


def replay(model, source, output):
    output.mkdir(parents=True)
    for arm in SITES:
        cache = output/("cache-"+arm)
        swaps = prepare(source, cache, arm)
        expected = choices(cache)
        path = output/(arm+".json")
        env = dict(os.environ, FLASHINFER_AUTOTUNE_CACHE_DIR=str(cache),
                   FLASHINFER_FP4_GEMM_DISABLE_STREAM_K="0", VLLM_ENABLE_V1_MULTIPROCESSING="0")
        subprocess.run([sys.executable, __file__, model, source, output, "--arm", arm],
                       env=env, check=True)
        if choices(cache) != expected:
            raise ValueError("tactics changed during replay")
        result = json.loads(path.read_bytes())
        path.write_text(json.dumps(dict(result, swaps=swaps))+"\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("model", "source", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--arm", choices=SITES)
    args = parser.parse_args()
    if args.arm:
        if os.getenv("FLASHINFER_AUTOTUNE_CACHE_DIR") != str(args.output/("cache-"+args.arm)):
            parser.error("use a fresh private replay directory")
        (args.output/(args.arm+".json")).write_text(json.dumps(run(args.model, False)))
    else:
        replay(args.model, args.source, args.output.resolve())
