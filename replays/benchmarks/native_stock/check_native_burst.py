"""Compare two BF16 workers on an identical live layout in ABBA order."""
from argparse import ArgumentParser
import json
from pathlib import Path

from check_client_burst import (check_budget, measure_stream, measurement_window,
                                read, relative_gains, verify, verify_order)
from staggered_panel import burst_panel, identity, schedule_digest, sequence_groups
from vllm_runtime import bf16_kv_bytes


def check(root, model, profile, budget, seed, width):
    panel = burst_panel(sequence_groups(model, profile, seed)[0], width)
    expected = dict(identity(model), seed=seed, schedule=schedule_digest(panel))
    kv_bytes = bf16_kv_bytes(json.loads((model / "config.json").read_text()), 4)
    configs, windows, costs, peaks = [], [], [], []
    reference = None
    for name in "abcd":
        run = read(root, name)
        verify(run, expected, "muxrt", "bf16", kv_bytes)
        peaks.append(run["gpu_memory"]["peak_bytes"])
        if not check_budget(run, budget):
            raise ValueError("memory budget exceeded")
        trials, single = run.pop("trials"), run.pop("single")
        rates, rows, output, _ = measure_stream(panel, trials, width, single)
        windows.append(measurement_window(run.pop("starts"), single, trials))
        if reference is not None and reference != output:
            raise ValueError("generated token IDs changed")
        reference = output
        costs.append(tuple(map(sum, zip(*rows, strict=True))))
        configs.append(run)
        print(name, run["layout"], "input / decode / end-to-end", [round(r, 2) for r in rates])
    verify_order([(windows[0], windows[1]), (windows[3], windows[2])])
    if sorted(windows) != windows:
        raise ValueError("expected chronological ABBA runs")
    workers = [r.pop("worker") for r in configs]
    if workers != workers[::-1] or workers[0] == workers[1]:
        raise ValueError("expected two distinct workers in ABBA order")
    if any(r != configs[0] for r in configs):
        raise ValueError("service configuration changed")
    if max(peaks[1:3]) > max(peaks[::3]):
        raise ValueError("higher sampled peak")
    old, new = [map(sum, zip(*group, strict=True)) for group in (costs[::3], costs[1:3])]
    print("pooled gain %", [round(v, 2) for v in relative_gains(old, new)])
    return reference


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("root", "model", "profile"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--width", type=int, choices=(1, 2, 4), default=4)
    check(**vars(parser.parse_args()))
