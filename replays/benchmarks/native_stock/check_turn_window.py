"""Audit a CUDA worker comparison on calibrated late arrivals."""
from pathlib import Path
from statistics import mean
import sys

from check_prefill_handoff import prefill
from check_shared_placement import read


def check(report, sweep, enabled=True):
    a, b = report["plans"]
    hashes = []
    for pair in zip(a, b, strict=True):
        hashes.append(tuple(p["files"].pop("worker") for p in pair))
        if pair[0] != pair[1]:
            raise ValueError("placement or model changed")
    if len(set(hashes)) != 1 or hashes[0][0] == hashes[0][1]:
        raise ValueError("expected two distinct worker builds")
    delays = list(range(2, 17, 2)) if sweep else [4]*8
    if (report["delays_ms"] != delays or report["seed"] != 20261223 + sweep
            or report["slack"] != ({"generate": 2983} if enabled else {})):
        raise ValueError("unexpected timing setup")
    end = 0
    metrics = [[], []]
    reference = None
    for run, idx in zip(report["runs"], (0, 1, 1, 0), strict=True):
        mem = run["gpu_memory"]
        if (run["placement"] != idx or not end < run["start"] < run["end"]
                or not 0 < mem["peak_bytes"] <= 7100 * 2**20
                or mem["active_samples"] <= 0 or mem["budget_mib"] != 7100):
            raise ValueError("invalid service order or memory")
        end = run["end"]
        tokens = []
        for trial, delay in zip(run["trials"], delays, strict=True):
            if trial["delay"] < delay * 10**6:
                raise ValueError("early submission")
            rows, short, long = prefill(trial, enabled)
            tokens.extend(row["tokens"] for row in rows)
            _, _, _, start, finish, hint = rows[0]["trace"][0]
            metrics[idx].append(((finish-(hint if enabled else start))/1000, short/1e6, long/1e6, mem["peak_bytes"]/2**20))
        if reference is not None and tokens != reference:
            raise ValueError("changed output after prefill resume")
        reference = tokens
    for worker, samples in zip(hashes[0], metrics, strict=True):
        handoff, short, long, peak = zip(*samples, strict=True)
        print(worker[:8], "mean handoff" if enabled else "mean prefill", "short, long ms", [round(mean(x), 3) for x in (handoff, short, long)],
              "within 24 ms", sum(t <= 24 for t in short), "peak MiB", max(peak))
    return hashes[0], report["binary"]


if __name__ == "__main__":
    root = Path(sys.argv[1])
    reference = check(read(root, "paired"), False)
    for name, sweep, enabled in [("paired-sweep", True, True), ("quiet", False, False)]:
        if reference != check(read(root, name), sweep, enabled):
            raise ValueError("worker or host changed between panels")
