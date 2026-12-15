"""Verify isolated and mixed native checkpoints share prompts, binaries and timing rules."""
import gzip
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import mean
import sys

from agent_mix import arrivals, PRIORITY
from check_dual import inspect
from whisper_bench import wer
from whisper_reference import TEXT
from dual import fixture, JFK, MODELS
from qwen_bench import QUESTIONS, FACTS, normalize


def check(root):
    def read(name):
        return gzip.decompress((root/(name+".json.gz")).read_bytes())

    base = fixture("native")
    summary = {}
    common = workers = other = None
    checkpoints = []
    for mode in ("bf16", "w8"):
        raw = read(mode+"-iso")
        isolated = json.loads(raw)
        prompts = []
        exact = 0
        seconds = 0
        for row, (key, ids, expected) in zip(isolated["rows"], base, strict=True):
            tokens = row["tokens"]
            if (row["id"] != key or len(tokens) != 64 or row["bf16_match"] != (tokens == expected)
                    or not 0 < row["seconds"] or not isfinite(row["seconds"])):
                raise ValueError("bad isolated row")
            seconds += row["seconds"]
            exact += tokens == expected
            prompts.append((key, ids, tokens))
        if mode == "bf16" and exact != 16:
            raise ValueError("BF16 regression")
        for answer, (question, expected) in zip(isolated["quality"], QUESTIONS+FACTS, strict=True):
            if answer["question"] != question or normalize(answer["answer"]) != expected:
                raise ValueError("unexpected short answer")
        times, speeds, peaks = [], [], []
        files = None
        for trial in (1, 2):
            run = json.loads(read(mode+str(trial)))
            pair = run["files"]
            identity = (run["binary"], pair[MODELS["speech"]], pair[MODELS["chat"]]["worker"])
            common = common or identity
            files = files or pair
            if (run["engine"] != "native" or run["wav"] != JFK or common != identity or pair != files
                    or not run["cooperative_yield"] or run["window_ms"] != 13500 or "prefill_chunk" in run
                    or run["isolated_sha256"] != sha256(raw).hexdigest()):
                raise ValueError("mixed setup changed")
            panel, = run["panels"]
            if panel["period_ms"] != 300:
                raise ValueError("wrong speech period")
            stats, latency = inspect(panel, prompts, window_ms=13500,
                                     minimum_mib=8192 if mode == "bf16" else 4800)
            times.extend(latency)
            speeds.append(stats["chat_tokens_s"])
            peaks.append(stats["peak_mib"])
        checkpoints.append(files[MODELS["chat"]])
        summary[mode] = dict(exact_bf16_sequences=exact, short_answers=len(isolated["quality"]),
                             isolated_tokens_s=1024/seconds, mixed_tokens_s=speeds,
                             mixed_mean_tokens_s=mean(speeds), mixed_peak_mib=max(peaks),
                             speech_p99_ms=sorted(times)[ceil(.99*len(times))-1])
        four = json.loads(read("four-"+mode))
        workers = workers or four["workers"]
        if (four["binary_sha256"] != common[0] or workers != four["workers"]
                or workers[MODELS["chat"]] != common[2] or workers[MODELS["speech"]] != common[1]["worker"]
                or four["cycles"] != 5 or not four["stress"] or not four["cooperative_yield"]
                or four["independent"] or four["priority"] != PRIORITY
                or four["isolated_sha256"] != sha256(raw).hexdigest()):
            raise ValueError("four-model setup changed")
        panel, = four["panels"]
        schedule = {(role, due): i for due, role, i in arrivals(5, True)}
        latency = {role: [] for role in MODELS}
        outputs = {}
        if panel["mode"] != "grouped" or len(four["activation_grants"]) != 4:
            raise ValueError("missing shared worker")
        for row in panel["rows"]:
            role, due, result = row["role"], row["due_ms"], row["result"]
            i = schedule.pop((role, due))
            if not due <= row["sent_ms"] < row["finish_ms"]:
                raise ValueError("invalid arrival")
            latency[role].append(row["finish_ms"]-due)
            if role == "chat":
                if result != prompts[i][2]:
                    raise ValueError("chat differed from isolated reference")
            elif role == "speech":
                if wer(TEXT, result):
                    raise ValueError("speech mismatch")
            else:
                outputs[role, i] = result
        other = other or outputs
        if schedule or other != outputs:
            raise ValueError("incomplete panel or mismatched image or decision")
        summary[mode]["four"] = dict(peak_mib=four["peak_mib"],
            requests_s=165000/max(row["finish_ms"] for row in panel["rows"]),
            p99_ms={role: sorted(times)[ceil(.99*len(times))-1] for role, times in latency.items()})
    if checkpoints[0]["config.json"] == checkpoints[1]["config.json"] or not any(
            checkpoints[0][k] != checkpoints[1].get(k) for k in checkpoints[0] if k.endswith(".safetensors")):
        raise ValueError("expected distinct checkpoints")
    return summary


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
