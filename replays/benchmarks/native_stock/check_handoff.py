"""Audit priority notifications, partial KV publication and mixed-workload results."""
import gzip
import json
from math import ceil
from pathlib import Path
from statistics import mean, median
import sys

from check_dual import inspect
from dual import fixture, JFK, MODELS, TEXT, wer


def check(directory):
    def read(name):
        with gzip.open(directory/f"{name}.json.gz") as stream:
            return json.load(stream)

    raw = read("overlap")
    prompts = fixture("native")
    expected = [(rep, i, p) for rep in range(3) for i in range(16)
                for p in ([4, 0] if (rep+i)%2 else [0, 4])]
    if [(r["repeat"], r["index"], r["priority"]) for r in raw["rows"]] != expected or raw["wav"] != JFK:
        raise ValueError("incomplete controlled replay")
    handoffs = []
    for row in raw["rows"]:
        name, ids, tokens = prompts[row["index"]]
        if (row["name"] != name or row["length"] != len(ids) or row["cap"] is not None
                or row["tokens"] != tokens[:1] or wer(TEXT, row["text"])
                or not 10 <= row["sent_ms"] < row["speech_ms"]+10):
            raise ValueError("prompt, first token, speech or timing changed")
        chat, speech = row["chat"], row["speech"]
        if chat[-1][0] != "prefill" or chat[-1][3] != len(ids) or row["cached"][-1] != len(ids):
            raise ValueError("incomplete final commit")
        if row["priority"] == 0:
            if len(chat) != 1 or row["hints"] != [None] or speech[0][1] < chat[0][2]:
                raise ValueError("unexpected equal-priority interruption")
        else:
            first, last = chat
            hint, final = row["hints"]
            if (first[0] != "prefill_layers" or first[3] not in range(4, 36, 4)
                    or row["cached"] != [0, len(ids)] or final is not None
                    or not first[1] <= hint <= first[2] <= speech[0][1] <= speech[-1][2] <= last[1]):
                raise ValueError("handoff order or partial commit violation")
            handoffs.append((speech[0][1]-hint)/1000)
    summary = dict(overlap={}, stress={}, hint_to_dispatch_ms=dict(
        median=median(handoffs), maximum=max(handoffs)))
    for priority in (0, 4):
        group = [r for r in raw["rows"] if r["priority"] == priority]
        summary["overlap"][priority] = dict(speech_median_ms=median(r["speech_ms"] for r in group),
                                            speech_max_ms=max(r["speech_ms"] for r in group),
                                            first_mean_ms=mean(r["chat_ms"] for r in group))
    for mode in ("base", "auto"):
        times, speeds, peaks = [], [], []
        for trial in (1, 2):
            run = read(f"{mode}{trial}")
            if (run["cooperative_yield"] != (mode == "auto") or run["binary"] != raw["binary"]
                    or run["wav"] != JFK or run["engine"] != "native" or "prefill_chunk" in run
                    or {k:v["worker"] for k,v in run["files"].items()} != raw["workers"]):
                raise ValueError("stress configuration mismatch")
            panel, = run["panels"]
            if panel["period_ms"] != 300:
                raise ValueError("wrong period")
            stats, speech = inspect(panel, prompts)
            speeds.append(stats["chat_tokens_s"])
            peaks.append(stats["peak_mib"])
            times.extend(speech)
        summary["stress"][mode] = dict(tokens_s=speeds, peak_mib=peaks, speech_max_ms=max(times),
                                       speech_p99_ms=sorted(times)[ceil(.99*len(times))-1])
    pages = read("pages")
    if (pages["worker"] != raw["workers"][MODELS["chat"]]
            or pages["before"]["used_bytes"] != pages["after"]["used_bytes"]
            or pages["outputs"] != {prompts[i][0]: prompts[i][2] for i in (0, 2)}):
        raise ValueError("batch output or fixed allocation changed")
    for layer, pair in zip((4, 8), pages["pauses"], strict=True):
        if len(pair) != 2 or any(r["ok"]["telemetry"]["completed_layers"] != layer
                                 or r["ok"]["telemetry"]["cached_tokens"] != 0 for r in pair):
            raise ValueError("invalid batch resume")
    return summary


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
