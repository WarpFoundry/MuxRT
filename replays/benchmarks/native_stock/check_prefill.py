"""Audit speech dispatch between prompt turns and the ABBA stress replay."""
import gzip
import json
from math import ceil
from pathlib import Path
from statistics import mean, median
import sys

from check_dual import inspect
from dual import EVIDENCE, fixture, JFK, TEXT, wer


def check(folder):
    def read(name):
        with gzip.open(folder/f"{name}.json.gz") as f:
            return json.load(f)

    raw = read("overlap")
    if raw["wav"] != JFK:
        raise ValueError("unexpected recording")
    prompts = fixture("native")
    groups = {None: [], 64: [], 128: []}
    order = []
    for repeat in range(3):
        for index in range(16):
            shift = (index+repeat) % 3
            caps = list(groups)
            order.extend((repeat, index, cap) for cap in caps[shift:]+caps[:shift])
    if order != [(r["repeat"], r["index"], r["cap"]) for r in raw["rows"]]:
        raise ValueError("missing or reordered trials")
    for row in raw["rows"]:
        cap = row["cap"]
        name, ids, tokens = prompts[row["index"]]
        if (row["name"], row["length"], row["tokens"]) != (name, len(ids), tokens[:1]):
            raise ValueError("incorrect prompt or first token")
        if wer(TEXT, row["text"]) or not 10 <= row["sent_ms"] < 10+row["speech_ms"]:
            raise ValueError("wrong transcript or arrival")
        chat = row["chat"]
        chunks = [c[3] for c in chat]
        if (sum(chunks) != len(ids) or len(chunks) != ceil(len(ids)/(cap or 256))
                or max(chunks)-min(chunks) > 1 or any(c[0] != "prefill" for c in chat)):
            raise ValueError("unexpected prefill turns")
        merged = sorted(chat + row["speech"], key=lambda c: c[1])
        if any(c[1] >= c[2] for c in merged) or any(a[2] > b[1] for a,b in zip(merged, merged[1:])):
            raise ValueError("overlapping GPU traces")
        groups[cap].append(row)
    result = dict(overlap={}, stress={})
    for cap, rows in groups.items():
        result["overlap"][cap or 256] = dict(
            count=len(rows), split=sum(len(r["chat"]) > 1 for r in rows),
            speech_between=sum(r["chat"][0][2] <= r["speech"][0][1] < r["chat"][-1][1] for r in rows),
            speech_median_ms=median(r["speech_ms"] for r in rows),
            speech_max_ms=max(r["speech_ms"] for r in rows),
            mean_first_ms=mean(r["chat_ms"] for r in rows))
    for prefix, cap in (("base", None), ("cap", 64)):
        times, speeds = [], []
        for trial in (1, 2):
            run = read(f"{prefix}{trial}")
            if (run["binary"] != raw["binary"] or run["wav"] != JFK or run["engine"] != "native"
                    or run.get("prefill_chunk") != cap
                    or {k: v["worker"] for k,v in run["files"].items()} != raw["workers"]):
                raise ValueError("worker or request mismatch")
            panel, = run["panels"]
            if panel["period_ms"] != 300:
                raise ValueError("wrong arrival period")
            stats, speech = inspect(panel, prompts)
            times.extend(speech)
            speeds.append(stats["chat_tokens_s"])
        result["stress"][cap or 256] = dict(speech_p99_ms=sorted(times)[ceil(.99*len(times))-1],
                                           speech_max_ms=max(times), chat_tokens_s=speeds)
    shared = read("shared")
    responses = shared["responses"]
    if len(responses) != 48 or min(shared["max_batch_width"].values()) != 2:
        raise ValueError("missing shared responses or batches")
    for model in ("Qwen3-4B", "Qwen3-0.6B", "SmolLM2-135M-Instruct"):
        with gzip.open(EVIDENCE/"native-multi"/model/"a1.json.gz") as stream:
            run = json.load(stream)
        for r in run["rows"]:
            if r["repeat"] != -1:
                continue
            row = responses[model+"/"+r["id"]]
            if row["tokens"] != r["tokens"] or sum(row["chunks"]) != len(run["prompts"][r["id"]]):
                raise ValueError("generation or prompt coverage changed")
            if not 1 <= min(row["chunks"]) <= max(row["chunks"]) <= 64:
                raise ValueError("turn exceeds cap")
    base = EVIDENCE/"agent-mix"
    modal = read("modal")["outputs"]
    expected = json.loads((base/"residency/modal.json").read_text())["outputs"]
    for key, target in expected.items():
        if {**modal[key], "phases": target["phases"]} != target:
            raise ValueError("modal output changed")
    if modal["both"]["phases"].count("prefill") != 3:
        raise ValueError("expected split joint prefill")
    reference = json.loads((base/"capacity/dense-before.json").read_text())["Qwen3-4B"]["runs"]
    capacity = read("capacity")["Qwen3-4B"]["runs"]
    if [r["outputs"] for r in capacity] != [r["outputs"] for r in reference]:
        raise ValueError("full context generation changed")
    if any(r["phases"].count("prefill") != 16 for r in capacity):
        raise ValueError("incomplete full context turns")
    return result


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
