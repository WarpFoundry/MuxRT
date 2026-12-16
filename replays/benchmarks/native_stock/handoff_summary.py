"""Pool fixed and progress-triggered handoffs for one host-only or worker-only comparison."""
import contextlib
import gzip
import json
from math import ceil
from pathlib import Path
import sys

from check_sustained_openings import audit, fixed_trial, trial
from sustained_openings import BACKGROUND_TOKENS, PERIODS_MS


def compare(paths):
    cases = {}
    pair = None
    for path in paths:
        with gzip.open(path) as stream:
            data = json.load(stream)
        with contextlib.redirect_stdout(None):
            audit(data)
        key = (data["seed"], "periods_ms" in data)
        if key in cases:
            raise ValueError("duplicate seed and arrival mode")
        signature = (data["binaries"], data["plans"], data["slack"])
        # audit already checks that calibration and non-worker files match.
        if data["binaries"][0] != data["binaries"][1] and data["plans"][0] != data["plans"][1]:
            raise ValueError("host and workers both changed")
        if pair is not None and pair != signature:
            raise ValueError("need the same host and worker pair across seeds")
        pair = signature
        cases[key] = data

    for period in [*sorted(set(PERIODS_MS), reverse=True), None]:
        for index in (0, 1):
            times, walls, progress = [], [], 0
            aged = hints = pauses = gap = 0
            for (_, fixed), data in cases.items():
                if fixed != (period is not None):
                    continue
                for run in data["runs"]:
                    if run["index"] != index:
                        continue
                    for sample in run["trials"]:
                        if sample.get("period_ms") != period:
                            continue
                        if fixed:
                            stats = fixed_trial(sample, period)
                            times.extend(stats["delays"])
                            walls.append(stats["wall"])
                            progress += stats["progress"]
                            gap = max(gap, stats["gap"])
                            aged += stats["aged"]
                            hints += stats["aged_hints"]
                            pauses += stats["aged_pauses"]
                        else:
                            delays, _, wall = trial(sample, data["after"])
                            times.extend(delays)
                            walls.append(wall)
            if times:
                rate = 4000 * (BACKGROUND_TOKENS if period else 64) * len(walls) / sum(walls)
                print(period or "progress", index, sum(t <= 24 for t in times), "/", len(times),
                      "P95 ms", round(sorted(times)[ceil(.95 * len(times)) - 1], 3),
                      "during arrivals", progress if period else "-", "tokens/s", round(rate, 2),
                      "max gap ms", round(gap, 2) if period else "-",
                      "aged/hinted/paused", (aged, hints, pauses) if period else "-")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("supply one or more .json.gz reports")
    compare(map(Path, sys.argv[1:]))
