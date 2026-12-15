"""Audit per-request phase measurements against frozen outputs and labels."""
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys

from check_channel import check as baseline
from check_channel_prefill import load
from dual import fixture


def check(folder):
    prior = folder.parent/"channel"
    scores = baseline(prior)
    old = json.loads(load(folder.parent/"channel-prefill", "async"))
    files = json.loads(load(prior, "native"))["files"]
    prompts = fixture("native")
    worker = json.loads(load(folder, "rc18"))["worker"]
    if worker == old["worker"] or len(prompts) != 16:
        raise ValueError("unexpected worker or prompt count")

    def read(name, arm):
        data = json.loads(load(folder, name))
        engine = "vllm" if arm == "vllm" else "native"
        version = "0.35.0" if engine == "vllm" else "MuxRT 0.2.0-"+arm
        if (data["files"] != files or data["version"] != version or data["engine"] != engine
                or data.get("worker") != dict(rc17=old["worker"], rc18=worker).get(arm)):
            raise ValueError("different deployment")
        return data

    def measure(rows, reference):
        first = decode = wall = inputs = 0
        for row, ref, (key, ids, _) in zip(rows, reference, prompts, strict=True):
            times = [0]+row["us"]
            if (key != row["id"] or key != ref["id"] or row["inputs"] != len(ids)
                    or row["tokens"] != ref["tokens"] or len(times) != 65
                    or not isfinite(row["wall_us"]) or not times[-1] <= row["wall_us"]
                    or not all(a < b for a, b in zip(times, times[1:]))):
                raise ValueError("changed sequence or invalid times")
            first += times[1]
            decode += times[-1]-times[1]
            wall += row["wall_us"]
            inputs += len(ids)
        return dict(first_ms=first/16000, prompt_tokens_s=inputs*1e6/first,
                    decode_tokens_s=1008e6/decode, wall_tokens_s=1024e6/wall)

    summary = {}
    for arm in ("rc17", "rc18", "vllm"):
        runs = []
        ref = json.loads(load(prior, "vllm" if arm == "vllm" else "native"))
        for suffix in (("",) if arm == "rc17" else ("", "-b")):
            trials = read(arm+suffix, arm)["trials"]
            if len(trials) != (2 if arm == "rc17" else 3):
                raise ValueError("incomplete trials")
            runs.extend(measure(rows, ref["samples"][0]) for rows in trials)
        summary[arm] = dict(trials=runs, median={k:median(r[k] for r in runs) for k in runs[0]})

    # FP32 vs BF16 KV and internal trace vs engine step events in this archive.
    gates = dict(matched_precision=False, matched_event_boundaries=False)
    for metric in ("prompt_tokens_s", "decode_tokens_s"):
        gates[metric] = summary["rc18"]["median"][metric] > summary["vllm"]["median"][metric]
    labels = json.loads(load(prior, "labels"))
    for style, name, prior_name in (("plain", "plain", "native"), ("prefix", "quality", "native-prefix")):
        ref = json.loads(load(prior, prior_name))
        run = read(name, "rc18")
        if (run["panel"] != ref["panel"] or any((a["id"], a["token"]) != (b["id"], b["token"])
                for a, b in zip(run["quality"], ref["quality"], strict=True))):
            raise ValueError("quality panel or prediction changed")
        counts = {k:scores[k][style]["correct"] for k in ("bf16", "vllm", "native")}
        summary[style+"_correct"] = counts
        suffix = "-prefix" if style == "prefix" else ""
        external = json.loads(load(prior, "vllm"+suffix))
        wins = losses = invalid_losses = 0
        for item, a, b in zip(labels["rows"], run["quality"], external["quality"], strict=True):
            answer = labels["letters"][item["answer"]]
            wins += a["token"] == answer and b["token"] != answer
            if a["token"] != answer and b["token"] == answer:
                losses += 1
                choices = "ABCDEFGHIJ"[:item["choices"]]
                invalid_losses += a["token"] not in [labels["letters"][c] for c in choices]
        summary[style+"_vs_vllm"] = dict(wins=wins, losses=losses, invalid_losses=invalid_losses)
        gates[style] = counts["native"] >= max(counts.values())
    summary.update(gates=gates, passed=all(gates.values()))
    return summary


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
