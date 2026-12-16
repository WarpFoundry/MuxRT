"""Verify a queue waiting budget against calibration and delayed client arrivals."""
import json
from pathlib import Path
from statistics import mean
import sys

from check_prefill_handoff import decode
from check_shared_placement import read


def check(root):
    source = root.parent / "joint-calibration"
    short = read(source, "short-report")["samples"][0]
    old = read(source, "long-report")["smaller_layouts"][0]
    batch, = short["batches"]
    slack = batch["first_output_target_us"] - batch["first_output_us"]
    report = read(root, "long-report")
    candidates = report["samples"] + [report["smaller_profile"]] + report["smaller_layouts"]
    costs = []
    for candidate in candidates:
        item, = candidate["batches"]
        p95 = item["continuation_p95_us"]
        if item["continuation_target_us"] != slack or not 0 < p95 <= item["remaining_us"]:
            raise ValueError("invalid turn target or sample")
        costs.append(p95)
    risk = json.loads((root / "risk.json").read_text())
    chosen = report["smaller_profile"]
    selected = chosen["batches"][0]["continuation_p95_us"]
    if (risk["continuation_p95_us"] != selected or risk["excess_us"] != selected-slack
            or selected <= slack or selected not in costs):
        raise ValueError("queue risk differs from selected measurement")
    print("budget us", slack, "candidate p95 us", costs, "selected excess us", selected-slack)
    for name, seed in [("during", 20261226), ("verification", 20261227)]:
        data = read(root, name)
        control, planned = data["plans"]
        if (data["budget"] != 7100 or data["seed"] != seed or planned[0]["model"] != risk["peer_plan"]
                or [p["timing"] for p in control] != [old, short]
                or [p["timing"] for p in planned] != [chosen, short]
                or [p["files"] for p in planned] != [p["files"] for p in control]):
            raise ValueError("deployment mismatch")
        end, reference = 0, None
        groups = [[], []]
        for run, idx in zip(data["runs"], (0, 1, 1, 0), strict=True):
            mem = run["gpu_memory"]
            if (run["placement"] != idx or not end < run["start"] < run["end"]
                    or run["short_priority"] or len(run["trials"]) != 8
                    or not 0 < mem["peak_bytes"] <= data["budget"] * 2**20
                    or mem["active_samples"] <= 0 or mem["budget_mib"] != data["budget"]):
                raise ValueError("invalid measurement window")
            end = run["end"]
            tokens = []
            for i, (rows, submit) in enumerate(zip(run["trials"], run["submit_ns"], strict=True)):
                _, latency, duration = decode(rows, submit, 14+6*i)
                groups[idx].append((latency/1e6, duration/1e6, mem["peak_bytes"]/2**20))
                tokens.extend(r["tokens"] for r in rows)
            if reference is not None and tokens != reference:
                raise ValueError("outputs changed")
            reference = tokens
        for idx, group in enumerate(groups):
            foreground, background, peak = zip(*group, strict=True)
            print(seed, idx, "short/long ms", round(mean(foreground), 3), round(mean(background), 3),
                  "within 24 ms", sum(t <= 24 for t in foreground), "peak MiB", max(peak))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
