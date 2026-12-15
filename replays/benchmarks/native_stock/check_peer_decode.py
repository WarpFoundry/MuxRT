"""Check greedy outputs across solo, ongoing and incoming positions in the same release."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from check_auto_reduction import ROOT, identity, read, serial_panel
from check_pack_sites import DATA, WORKERS
from check_serial import check_configuration, measure
from check_staggered import mixed_times
from staggered_panel import paired_lengths, schedule_digest

FOLDER = DATA/"peers"
PROBES = {
    "shared": "1bbcb0148fb07c2d5161acbd151742aca51728ea3d63f12073e2e532c6e5e52f",
    "split": "9c13dd6aeb9143a13448257d1ae601e10f99cab29c89ba37434493d0de68e35d",
    "rows": "bcf4eb5789fa938c84383ee5dd4dc0866a840011e4ad3daa1cff7b1e0827d80f",
}


def verify_pair(trial, pair, index, cap):
    a, b = trial
    if not 240000 <= b["accepted"]-a["accepted"] <= 260000:
        raise ValueError("unexpected arrival offset")
    shared = []
    for j, (row, (ids, count)) in enumerate(zip(trial, pair, strict=True)):
        reserved = bool(j and len(ids) > cap)
        times = mixed_times(row, len(ids), cap, reserved)
        if (row["id"] != 2*index+j+1 or count != 64 or len(row["tokens"]) != count
                or len(times) != count or not times[0] < times[-1]):
            raise ValueError("invalid sequence")
        if not j and not times[0] < b["accepted"] < times[-1]:
            raise ValueError("first request not decoding at second arrival")
        stamps = {}
        for phase, _, width, start, *_ in row["trace"]:
            if phase == "prefill" and width != 1+reserved:
                raise ValueError("unexpected prefill width")
            if width == 2:
                if start in stamps:
                    raise ValueError("duplicate shared dispatch")
                stamps[start] = phase
        shared.append(stamps)
    if (shared[0].keys() != shared[1].keys() or set(shared[0].values()) != {"decode"}
            or "decode" not in shared[1].values()):
        raise ValueError("missing shared decode or unmatched dispatch")
    return list(shared[1].values()).count("prefill"), list(shared[1].values()).count("decode")


def reference(mode, model):
    serial = read(DATA, mode+"-serial")
    panel = serial_panel(serial["tokenizer"])
    stock = read(ROOT, mode+"-vllm")
    check_configuration(mode, panel, read(ROOT, mode+"-native"), stock)
    if (serial["files"] != identity(model)["files"] or serial["files"] != stock["files"]
            or serial["gpu"] != stock["gpu"] or serial["schedule"] != schedule_digest(panel)
            or serial["worker"] != WORKERS["release"] or serial["version"] != "MuxRT math-preview"):
        raise ValueError("different serial deployment")
    native, control = measure(panel, serial, True), measure(panel, stock, False)
    if [r[-1] for r in native] != [r[-1] for r in control] or native[0][0] != 1:
        raise ValueError("different serial tokens or fixture")
    expected = {tuple(ids): row[-1] for ((ids, _),), row in zip(panel, native, strict=True)}
    if len(expected) != 16 or any(expected[tuple(ids)] != row[-1] for ((ids, _),), row in zip(panel, native)):
        raise ValueError("serial repeat changed")
    return serial, expected


def evaluate(mode, serial, expected, route, worker, mixed, folder):
    run = read(folder, mode+("-"+route if route else ""))
    panel = paired_lengths(serial["tokenizer"])
    if (run["worker"] != worker or run["mixed"] is not mixed or run["schedule"] != schedule_digest(panel)
            or any(run[k] != v for k, v in serial.items() if k not in ("worker", "mixed", "schedule", "trials"))):
        raise ValueError("different peer settings")
    cap = (256 if mode == "bf16" else 320) if mixed else 1024
    changed, intervals = [], []
    prefill = decode = 0
    for i, (trial, pair) in enumerate(zip(run["trials"], panel, strict=True)):
        a, b = verify_pair(trial, pair, i, cap)
        prefill += a
        decode += b
        stamps = [end for phase, _, width, _, end, *_ in trial[1]["trace"] if phase == "decode" and width == 2]
        intervals.extend(y-x for x, y in zip(stamps, stamps[1:]))
        for j, (row, (ids, _)) in enumerate(zip(trial, pair, strict=True)):
            baseline = expected[tuple(ids)]
            if row["tokens"] != baseline:
                first = next(k for k, (x, y) in enumerate(zip(row["tokens"], baseline, strict=True)) if x != y)
                changed.append((i, j, len(ids), first))
    print(mode, "mixed" if mixed else "default", route or "release", "shared prefill/decode", prefill, decode,
          "median paired interval us", median(intervals),
          "different", len(changed), "pair, role, length, first index", changed)
    return changed, median(intervals)


def compare(mode, serial, expected, route, worker, mixed=True):
    folder = FOLDER if mixed else FOLDER/"default"
    changed, _ = evaluate(mode, serial, expected, route, worker, mixed, folder)
    return changed


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("bf16", type=Path)
    parser.add_argument("nvfp4", type=Path)
    args = parser.parse_args()
    results = []
    for mode, model in vars(args).items():
        serial, expected = reference(mode, model)
        routes = {"": WORKERS["release"]}
        if mode == "bf16":
            routes.update(PROBES)
        for route, worker in routes.items():
            results.append(compare(mode, serial, expected, route, worker))
            if route != "split":
                results.append(compare(mode, serial, expected, route, worker, mixed=False))
    if any(results):
        raise SystemExit("Peer generation changed relative to solo generation")
