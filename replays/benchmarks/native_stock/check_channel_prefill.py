"""Audit asynchronous W8 prefill, archived quality IDs and open-loop dual panels."""
import gzip
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import mean, median
import sys

from check_channel import check as check_baseline
from check_dual import inspect
from dual import EVIDENCE, JFK, MODELS, fixture


def load(folder, name):
    return gzip.decompress((folder/(name+".json.gz")).read_bytes())


def check(folder):
    prior = folder.parent/"channel"
    baseline = check_baseline(prior)
    native = load(folder, "async")
    newer = json.loads(native)
    old = json.loads(load(prior, "native-prefix"))
    if (newer["files"] != old["files"] or newer["panel"] != old["panel"] or newer["engine"] != "native"
            or newer["version"] != "MuxRT 0.2.0-rc17" or newer["worker"] == old["worker"]
            or len(newer["samples"]) != 3):
        raise ValueError("changed inputs or unexpected worker")

    def seconds(row):
        if not isfinite(row["seconds"]) or row["seconds"] <= 0:
            raise ValueError("invalid timing")
        return row["seconds"]

    for group in ("quality", "first"):
        if any((a["id"], a["token"]) != (b["id"], b["token"])
               for a, b in zip(newer[group], old[group], strict=True)):
            raise ValueError("first token changed")
    speeds, resident = [], []
    for trial in newer["samples"]:
        for row, ref in zip(trial, old["samples"][0], strict=True):
            if row["id"] != ref["id"] or row["tokens"] != ref["tokens"] or not row["resident_mib"] > 0:
                raise ValueError("changed continuation or missing process")
            resident.append(row["resident_mib"])
        speeds.append(1024/sum(seconds(r) for r in trial))
    summary = dict(first_ms=1000*mean(seconds(r) for r in newer["first"]),
                   quality_ms=1000*mean(seconds(r) for r in newer["quality"]),
                   tokens_s=speeds, resident_mib=max(resident),
                   native_over_vllm=median(speeds)/baseline["vllm"]["median_tokens_s"])
    if [row[:2] for row in fixture("native")] != [row[:2] for row in fixture("external")]:
        raise ValueError("different inputs across engines")
    chat_files = None
    for arm in ("native", "external"):
        run = json.loads(load(folder, "dual-"+arm))
        reference = native if arm == "native" else load(prior, "vllm")
        if (run["isolated_sha256"] != sha256(reference).hexdigest() or run["engine"] != arm
                or run["wav"] != JFK or run["window_ms"] != 11400 or len(run["panels"]) != 3
                or run["cooperative_yield"] != (arm == "native") or "prefill_chunk" in run):
            raise ValueError("unexpected workload")
        chat_files = chat_files or run["files"]
        if run["files"] != chat_files or chat_files[MODELS["chat"]]["worker"] != newer["worker"]:
            raise ValueError("deployment mismatch")
        for name, digest in newer["files"].items():
            if name.endswith(".safetensors") or name == "config.json":
                if chat_files[MODELS["chat"]][name] != digest:
                    raise ValueError("different checkpoint")
        if arm == "external":
            fp16 = json.loads((EVIDENCE/"whisper-tiny/reference.json").read_text())["fp16"]
            versions = run["versions"]
            if (versions["vllm"] != "0.35.0" or versions["kv_mib"] != 288
                    or versions["faster_whisper"] != "1.2.1" or run["fp16"] != fp16):
                raise ValueError("external settings mismatch")
        prompts = []
        for (key, ids, _), row in zip(fixture("native"), json.loads(reference)["samples"][0], strict=True):
            if key != row["id"]:
                raise ValueError("different prompt order")
            prompts.append((key, ids, row["tokens"]))
        rates, peaks, times = [], [], []
        for panel in run["panels"]:
            if panel["period_ms"] != 300:
                raise ValueError("wrong arrival rate")
            stats, speech = inspect(panel, prompts, window_ms=11400, minimum_mib=4800)
            rates.append(stats["chat_tokens_s"])
            peaks.append(stats["peak_mib"])
            times.extend(speech)
        summary[arm] = dict(chat_tokens_s=rates, median_tokens_s=median(rates), peak_mib=max(peaks),
                            speech_count=len(times), speech_median_ms=median(times),
                            speech_p99_ms=sorted(times)[ceil(.99*len(times))-1], speech_max_ms=max(times))
    return summary


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
