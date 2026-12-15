"""Offline audit of interleaved Qwen3-4B and Whisper-tiny trials."""
from collections import defaultdict
import gzip
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median
import sys

from dual import fixture, JFK, TEXT, wer, EVIDENCE


def inspect(panel, prompts, *, window_ms=18000, minimum_mib=8192):
    period = panel["period_ms"]
    schedule = list(range(225, window_ms, period))
    chats, speech, lag = [], [], []
    end = 0.
    for row in panel["rows"]:
        due, sent, finish = (row[k+"_ms"] for k in ("due", "sent", "finish"))
        if not all(map(isfinite, (due, sent, finish))) or not 0 <= due <= sent < finish:
            raise ValueError("invalid arrival times")
        end = max(end, finish)
        if row["role"] == "chat":
            index = len(chats)
            if row["index"] != index or row["output"] != prompts[index][2] or len(row["output"]) != 64:
                raise ValueError("chat differed from the isolated output")
            if due != sent or (chats and sent < chats[-1]):
                raise ValueError("overlapping chat requests")
            chats.append(finish)
        elif row["role"] == "speech":
            if row["index"] != len(speech) or due != schedule[len(speech)] or wer(TEXT, row["output"]):
                raise ValueError("speech arrival or transcript mismatch")
            speech.append(finish-due)
            lag.append(sent-due)
        else:
            raise ValueError("unknown task")
    if len(chats) != 16 or len(speech) != len(schedule) or chats[-1] < schedule[-1]:
        raise ValueError("incomplete mixed panel")
    if panel["samples"] < end/40 or panel["peak_bytes"] < minimum_mib * 2**20:
        raise ValueError("insufficient memory coverage")
    return dict(chat_tokens_s=1024000/chats[-1], requests_s=len(panel["rows"])*1000/end,
                peak_mib=panel["peak_bytes"]/2**20, max_send_lag_ms=max(lag)), speech


def check(folder):
    profiles = {name: fixture(name) for name in ("external", "native")}
    a, b = profiles.values()
    if len(a) != 16 or [r[:2] for r in a] != [r[:2] for r in b]:
        raise ValueError("different prompt panels")
    data = defaultdict(list)
    overlaps = []
    files = binary = versions = None
    fp16 = json.loads((EVIDENCE/"whisper-tiny/reference.json").read_text())["fp16"]
    for i in range(1, 4):
        for engine in profiles:
            with gzip.open(folder/f"{i}-{engine}.json.gz") as f:
                run = json.load(f)
            files = files or run["files"]
            if run["engine"] != engine or run["files"] != files or run["wav"] != JFK:
                raise ValueError("workload mismatch")
            if engine == "external":
                versions = versions or run["versions"]
                if versions != run["versions"] or versions["kv_mib"] != 288 or run["fp16"] != fp16:
                    raise ValueError("external engine mismatch")
            else:
                binary = binary or run["binary"]
                if binary != run["binary"]:
                    raise ValueError("native engine mismatch")
            periods = [300, 3000] if i == 2 else [3000, 300]
            if [p["period_ms"] for p in run["panels"]] != periods:
                raise ValueError("panel order mismatch")
            for panel in run["panels"]:
                data[panel["period_ms"], engine].append(inspect(panel, profiles[engine]))
                if panel["period_ms"] == 300 and engine == "native":
                    rows = panel["rows"]
                    worst = max((r for r in rows if r["role"] == "speech"),
                                key=lambda r: r["finish_ms"]-r["due_ms"])
                    chat = next((r for r in rows if r["role"] == "chat"
                                 and r["sent_ms"] <= worst["due_ms"] <= r["finish_ms"]), None)
                    overlaps.append(dict(trial=i, speech_ms=worst["finish_ms"]-worst["due_ms"],
                                         chat_id=a[chat["index"]][0] if chat else None,
                                         prompt_tokens=len(a[chat["index"]][1]) if chat else None,
                                         offset_ms=worst["due_ms"]-chat["sent_ms"] if chat else None))
    weights = json.loads((folder/"weights.json").read_text())
    for model in ("Qwen3-4B", "whisper-tiny"):
        digests = {name: v["sha256"] for name, v in weights[model].items()}
        if not digests or digests != {k:v for k,v in files[model].items() if k.endswith(".safetensors")}:
            raise ValueError("different weight files")
    resident = sum(v["tensor_bytes"] for v in weights["Qwen3-4B"].values())
    report = dict(worst_native_speech=overlaps, qwen_bf16_mib=resident/2**20, first_match=sum(x[2][0] == y[2][0] for x, y in zip(a,b)),
                  full_match=sum(x[2] == y[2] for x, y in zip(a,b)), panels={})
    for period in (3000, 300):
        stats = {}
        for engine in profiles:
            rows, times = zip(*data[period, engine])
            values = sorted(v for t in times for v in t)
            metrics = {k: median(r[k] for r in rows) for k in rows[0]}
            metrics.update(speech_count=len(values), speech_p50_ms=median(values),
                           speech_p99_ms=values[ceil(.99*len(values))-1],
                           speech_max_ms=max(values), worst_send_lag_ms=max(r["max_send_lag_ms"] for r in rows))
            stats[engine] = metrics
        stats["delta_pct"] = {k: 100*(stats["native"][k]/stats["external"][k]-1)
                              for k in ("chat_tokens_s", "requests_s", "peak_mib", "speech_p99_ms")}
        stats["target_peak_mib"] = .8*stats["external"]["peak_mib"]
        report["panels"][period] = stats
    with gzip.open(folder/"independent.json.gz") as f:
        control = json.load(f)
    if control["files"] != files or control["engine"] != "independent" or control["binary"] != binary:
        raise ValueError("independent controller uses a different deployment")
    if [p["period_ms"] for p in control["panels"]] != [3000, 300]:
        raise ValueError("missing independent panel")
    for panel in control["panels"]:
        values, speech = inspect(panel, profiles["native"])
        values.update(speech_count=len(speech), speech_p50_ms=median(speech), speech_max_ms=max(speech))
        report["panels"][panel["period_ms"]]["independent_once"] = values
    return report


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
