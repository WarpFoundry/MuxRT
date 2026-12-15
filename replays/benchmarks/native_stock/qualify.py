"""Recompute per-checkpoint comparisons and verify the on-demand session claim."""
import gzip
import json
import math
from pathlib import Path
from statistics import median
import sys

from compare import PANEL
from report import read


def summarize(paths):
    with gzip.open(PANEL, "rt") as f:
        samples = {r["id"]: r["input_ids"][0] for r in map(json.loads, f) if r["repeat"] == 0}
    groups = {"native": [], "vllm": []}
    prompts = None
    models = set()
    for path in paths:
        run, metrics = read(path, samples)
        panel = run.get("prompts", samples)
        if list(panel) != list(samples) or (prompts is not None and prompts != panel):
            raise ValueError(f"input mismatch in {path}")
        prompts = panel
        models.add(run["model"])
        if not all(math.isfinite(v) and v > 0 for v in metrics):
            raise ValueError(f"invalid timing in {path}")
        full = {r["id"]: r["tokens"] for r in run["rows"] if r["repeat"] == -1}
        for r in run["rows"]:
            if r["seconds"] <= 0 or r["tokens"] != full[r["id"]][:len(r["tokens"])]:
                raise ValueError(f"unstable greedy output or invalid time in {path}")
        group = groups[run["engine"]]
        if group and (run["version"], full) != group[0][:2]:
            raise ValueError(f"version or token mismatch in {path}")
        group.append((run["version"], full, metrics))
    if len(models) != 1 or any(len({r[2] for r in g}) < 3 for g in groups.values()):
        raise ValueError("expected one checkpoint and at least three runs per engine")
    a, b = groups["native"][0][1], groups["vllm"][0][1]
    summary = dict(model=models.pop(), prompts=len(prompts),
                   first_matches=sum(a[key][0] == b[key][0] for key in a),
                   full_matches=sum(a[key] == b[key] for key in a))
    differences = [(i, key, x, y) for key in a
                   for i, (x, y) in enumerate(zip(a[key], b[key])) if x != y]
    if differences:
        index, key, x, y = min(differences)
        oracle = json.loads((paths[0].parent/"earliest.json").read_text())
        if (oracle["index"], oracle["id"], oracle["native"], oracle["external"]) != (index, key, x, y):
            raise ValueError("oracle does not cover the earliest divergence")
        summary["earliest_matches_fp64"] = oracle["fp64"] == x
    names = ["session_s", "first_response_s", "one_ms", "full_ms", "tokens_s", "estimated_decode_tokens_s"]
    for engine, group in groups.items():
        values = [item[2] for item in group]
        summary[engine] = {name: round(median(col), 4) for name, col in zip(names, zip(*values))}
        summary[engine]["sessions"] = [round(v[0], 4) for v in values]
    summary["session_time_saved_pct"] = round(
        100*(1-summary["native"]["session_s"]/summary["vllm"]["session_s"]), 2)
    return summary


def main(folder):
    shared = json.loads((folder/"shared.json").read_text())
    rows = []
    for directory in sorted(folder.iterdir()):
        if directory.is_dir():
            row = summarize(sorted(directory.glob("*.json.gz")))
            if row["model"] != directory.name:
                raise ValueError("wrong evidence directory")
            rows.append(row)
    names = {row["model"] for row in rows}
    if len(names) < 2 or len(names) != len(rows) or names != set(shared["max_batch_width"]):
        raise ValueError("shared and isolated model coverage must agree")
    if (not shared["all_match"] or shared["requests"] != 16*len(rows)
            or shared["tokens"] != 1024*len(rows)):
        raise ValueError("incomplete shared validation")
    replies = shared["responses"].copy()
    for model in names:
        with gzip.open(folder/model/"a1.json.gz", "rt") as f:
            run = json.load(f)
        width = 0
        for row in run["rows"]:
            if row["repeat"] != -1:
                continue
            reply = replies.pop(model+"/"+row["id"])
            if reply["tokens"] != row["tokens"]:
                raise ValueError(f"mixed workload mismatch for {model}")
            width = max(width, reply["width"])
        if width != 2 or width != shared["max_batch_width"][model]:
            raise ValueError(f"missing two-session batch for {model}")
    if replies:
        raise ValueError("unexpected shared responses")
    print(json.dumps(rows, indent=2))
    if any(row["session_time_saved_pct"] <= 0 for row in rows):
        raise SystemExit("on-demand improvement missing for at least one model")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
