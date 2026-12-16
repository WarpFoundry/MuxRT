"""Audit two budgets and three calibration strategies on the same deployment."""
import json
from pathlib import Path
from statistics import mean
import sys

from check_prefill_handoff import decode
from check_shared_placement import read


def check(root):
    long, short, q, s, both = [read(root, name+"-report")
                                for name in ("long", "short", "q", "s", "q-both")]
    if long["key"] != q["key"] or q["key"] != both["key"] or short["key"] != s["key"]:
        raise ValueError("plan identity changed between shared and isolated calibration")
    if "smaller_profile" in q or any("smaller_profile" not in r for r in (s, both, long, short)):
        raise ValueError("unexpected profile search")
    reference = identity = None
    end = 0
    for prefix, budget in [("", 7100), ("tight-", 6800)]:
        data = read(root, prefix+"during")
        control = json.loads((root / (prefix+"both.json")).read_text())
        original, joint = data["plans"]
        current = data["binary"], data["prompts"], [(p["model"], p["files"]) for p in original]
        if data["budget"] != budget or data["seed"] != 20261225 or identity not in (None, current):
            raise ValueError("benchmark settings changed")
        identity = current
        if [(p["model"], p["files"]) for p in joint] != current[2]:
            raise ValueError("release changed")
        if [p["timing"] for p in original] != [q["samples"][0], s["samples"][0]]:
            raise ValueError("wrong restricted baseline")
        def choice(report):
            return report["smaller_profile"] if prefix else report["smaller_layouts"][0]
        if ([p["timing"] for p in joint] != [choice(long), short["samples"][0]]
                or [p["timing"] for p in control] != [choice(both), s["samples"][0]]):
            raise ValueError("selected timing missing from calibration")
        for p, c in zip(joint, control, strict=True):
            if (any(p[k] != c[k] for k in ("model", "profile", "resident_mib"))
                    or p["timing"]["layout"] != c["layout"]):
                raise ValueError("separate full search picked another plan")
        samples = [[], []]
        for run, index in zip(data["runs"], (0, 1, 1, 0), strict=True):
            memory = run["gpu_memory"]
            if (run["placement"] != index or run["short_priority"] or len(run["trials"]) != 8
                    or not end < run["start"] < run["end"] or memory["budget_mib"] != budget
                    or not 0 < memory["peak_bytes"] <= budget * 2**20 or not memory["active_samples"]):
                raise ValueError("invalid order, bursts or memory")
            end = run["end"]
            tokens = []
            for i, (rows, submit) in enumerate(zip(run["trials"], run["submit_ns"], strict=True)):
                _, latency, duration = decode(rows, submit, 14 + i*6)
                samples[index].append((duration/1e6, latency/1e6, memory["peak_bytes"]/2**20))
                tokens.extend(r["tokens"] for r in rows)
            if reference is not None and reference != tokens:
                raise ValueError("output tokens changed")
            reference = tokens
        for group in samples:
            duration, latency, peak = zip(*group, strict=True)
            print(budget, "long/short ms", round(mean(duration), 3), round(mean(latency), 3),
                  "within 24 ms", sum(x <= 24 for x in latency), "peak MiB", max(peak))
        print("throughput gain %", round(100*(sum(x[0] for x in samples[0]) /
                                             sum(x[0] for x in samples[1])-1), 2))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
