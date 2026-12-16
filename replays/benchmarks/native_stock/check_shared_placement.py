"""Audit paired shared-placement reports without a CUDA device."""
import gzip
import json
from pathlib import Path
from statistics import mean
import sys


def read(root, key):
    with gzip.open(root / (key + ".json.gz"), "rt") as src:
        return json.load(src)


def check(root):
    q, s, target = [read(root, name) for name in ("long", "short", "target")]
    a, b, c = [read(root, name) for name in ("replay", "latency", "priority")]
    if target["samples"][0]["batches"][0]["first_output_target_us"] != 24000:
        raise ValueError("unexpected first output target")
    if c["plans"] != [b["plans"][1]] * 2:
        raise ValueError("priority comparison changed plans")
    if any(not a[k] == b[k] == c[k] for k in ("prompts", "seed", "budget", "binary")):
        raise ValueError("different replay settings")
    if b["plans"][0] != a["plans"][1]:
        raise ValueError("throughput placement changed")
    automatic = read(root, "slack")
    batch, = target["samples"][0]["batches"]
    slack = max(0, batch["first_output_target_us"] - batch["first_output_us"])
    baseline, hinted = automatic["plans"]
    if (baseline != c["plans"][0] or automatic["budget"] != c["budget"]
            or automatic["seed"] == c["seed"] or automatic["prompts"] == c["prompts"]
            or hinted != [dict(baseline[0], opening_slack_us={}),
                          dict(baseline[1], opening_slack_us={batch["opening_trial"]["task"]: slack})]):
        raise ValueError("invalid calibration slack comparison")
    first = a["plans"][0]
    reference = None
    end = 0
    for data, expected in [
        (a, [(q["samples"][0], s["samples"][0]), (q["samples"][1], s["smaller_profile"])]),
        (b, [(q["samples"][1], s["smaller_profile"]), (q["samples"][0], target["samples"][0])]),
        (c, [(q["samples"][0], target["samples"][0])] * 2),
        (automatic, [(q["samples"][0], target["samples"][0])] * 2),
    ]:
        if data is automatic:
            reference = None  # Independent prompts on the new host build.
            end = 0
        for plans, pair in zip(data["plans"], expected, strict=True):
            for plan, base, timing in zip(plans, first, pair, strict=True):
                if (plan["timing"] != timing or plan["model"] != base["model"]
                        or plan["files"] != base["files"] or not plan["files"].get("worker")):
                    raise ValueError("calibration or release changed")
            compact = pair[1] == s["smaller_profile"]
            if ([p["profile"] for p in plans] != ["resident", "single-copy" if compact else "resident"]
                    or pair[0]["layout"] != ("row-cache-28" if compact else None)
                    or pair[1]["layout"] is not None):
                raise ValueError("unexpected assignment")
        metrics = [[], []]
        for run, idx in zip(data["runs"], (0, 1, 1, 0), strict=True):
            if run.get("short_priority", 0) != (2 if data is c and idx else 0):
                raise ValueError("unexpected priority")
            mem = run["gpu_memory"]
            if (run["placement"] != idx or not end < run["start"] < run["end"]
                    or not 0 < mem["peak_bytes"] <= data["budget"] * 2**20
                    or mem["budget_mib"] != data["budget"] or mem["active_samples"] <= 0):
                raise ValueError("invalid run order or peak")
            end = run["end"]
            if len(run["trials"]) != 8:
                raise ValueError("incomplete panel")
            tokens = []
            for rows in run["trials"]:
                for row, size in zip(rows, [64]*4 + [1]*4, strict=True):
                    times = row["ns"]
                    if (len(row["tokens"]) != size or len(times) != size or times[0] <= 0
                            or any(x >= y for x, y in zip(times, times[1:]))):
                        raise ValueError("invalid streamed response")
                    tokens.append(row["tokens"])
                metrics[idx].append((max(r["ns"][-1] for r in rows)/1e6,
                                     max(r["ns"][-1] for r in rows[4:])/1e6, mem["peak_bytes"]/2**20))
            if reference is not None and tokens != reference:
                raise ValueError("output token mismatch")
            reference = tokens
        for rows in metrics:
            full, short, peak = zip(*rows, strict=True)
            print("mean mixed ms, mean short ms, max short ms, short bursts over 24 ms, peak MiB",
                  round(mean(full), 3), round(mean(short), 3), round(max(short), 3), sum(t > 24 for t in short), max(peak))
        print("throughput change %", round(100*(sum(x[0] for x in metrics[0]) /
                                                sum(x[0] for x in metrics[1])-1), 2))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
