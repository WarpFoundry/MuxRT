"""Verify matched weights, per-step outputs and the NVFP4 attention packing replay."""
import argparse
import json
from pathlib import Path
from statistics import median

from check_cache_widths import stats
from check_long_prefill import ANCHORS, read, recipes
from check_terminal import VERSION, WORKER as BASE
from dual import fixture

ROOT = ANCHORS.parent / "nvfp4-attention"
WORKER = "f80795363624f8d2ccfffcf909769f27621f4c5ee2976d9f3f70a31fe382d87a"
PROTOTYPE = "beb16214a740860a112f653d3072dbc1759a88c548687ea1b751cd9d5c6fc828"


def sustained(root=ROOT, base=BASE, worker=WORKER):
    report = read(root, "turns")
    if report["workers"] != [base, worker] or len(report["results"]) != 16:
        raise ValueError("unexpected builds or sample count")
    prompts = fixture("native")
    result = {}
    for width in (1, 2):
        totals = [[], []]
        for i, arms in enumerate(report["results"][8*(width-1):8*width]):
            ids = sorted(p[0] for p in prompts[2*i:2*i+width])
            if len(arms) != 2 or arms[0]["tokens"] != arms[1]["tokens"]:
                raise ValueError("changed continuation")
            for sample, sums in zip(arms, totals):
                if (sample["ids"] != ids or len(sample["tokens"]) != width
                        or any(len(seq) != 512 for seq in sample["tokens"])
                        or len(sample["us"]) != 511 or min(sample["us"]) <= 0):
                    raise ValueError("invalid decode trace")
                sums.append(sum(sample["us"]))
        old, new = [width*511*8e6/sum(t) for t in totals]
        result[width] = dict(old=old, new=new, change_pct=100*(new/old-1),
                             faster=sum(a>b for a, b in zip(*totals)))
    return result


def short():
    control = read(ANCHORS.parent/"recipe-pairs"/"flashinfer", "nvfp4-vllm-group")
    rates = [[], []]
    for name in ("old1", "new1", "new2", "old2"):
        candidate = name.startswith("new")
        run = read(ROOT, name)
        if (run["worker"] != (PROTOTYPE if candidate else BASE) or run["version"] != VERSION
                or run["device_resident_mib"] != 4462 or run["engine"] != "native"
                or any(run[k] != control[k] for k in ("files", "input_sha256", "gpu", "concurrency"))):
            raise ValueError("inconsistent timing configuration")
        stats(run, control["trials"][0], fixture("native"), False)
        for trial in run["trials"]:
            first = sum(max(r["us"][0] for r in pair["rows"]) for pair in trial)
            last = sum(max(r["us"][-1] for r in pair["rows"]) for pair in trial)
            rates[candidate].append(1008e6/(last-first))
    return list(map(median, rates))


def bf16():
    run = read(ROOT, "bf16-native-group")
    ref = read(ANCHORS.parent/"bf16-pair-cache", "bf16-vllm-group")
    if (run["worker"] != WORKER or run["version"] != VERSION or run["engine"] != "native"
            or run["device_resident_mib"] != 11293 or run["resident_layout"] != "gate-cache-36"
            or any(run[k] != ref[k] for k in ("files", "gpu", "input_sha256", "concurrency"))):
        raise ValueError("BF16 configuration changed")
    return stats(run, ref["trials"][0], fixture("native"), False)


def kernels():
    times = {(width, end): [[], []] for width in (1, 2) for end in (31, 255, 511, 1023)}
    for line in (ROOT/"latency.txt").read_text().splitlines():
        width, end, arm, us = line.split()
        if arm not in ("0", "1") or not 0 < float(us) < float("inf"):
            raise ValueError("invalid CUDA event")
        times[int(width), int(end)][int(arm)].append(float(us))
    if any(len(arm) != 11 for pair in times.values() for arm in pair):
        raise ValueError("missing graph trials")
    return {f"{width}/{end+1}": list(map(median, pair)) for (width, end), pair in times.items()}


def check(model, panel):
    chat = recipes(ANCHORS.parent/"recipe-pairs", "nvfp4", model, panel,
                   flashinfer=True, candidate=(ROOT, VERSION, WORKER))
    if chat["choices"]["changed"] or chat["sequence"]["changed"]:
        raise ValueError("accuracy drift")
    for case in ("group", "sequence", "choices"):
        if read(ROOT, "nvfp4-native-"+case)["device_resident_mib"] != 4462:
            raise ValueError("reservation changed")
    return dict(chat=chat, sustained=sustained(), prototype=short(),
                bf16=bf16(), kernel_us=kernels())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("panel", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.model, args.panel), indent=2))
