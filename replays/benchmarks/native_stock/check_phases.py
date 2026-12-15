"""Audit per-request phase measurements against frozen outputs and labels."""
import json
from math import isfinite
from pathlib import Path
from statistics import median

from check_channel import check as baseline
from check_channel_prefill import load
from dual import fixture


def compare_wall(run, reference):
    sample, = run["samples"]
    changed = []
    first = full = 0
    for a, b, c in zip(sample, reference, run["first"], strict=True):
        if (a["id"] != b["id"] or c["id"] != a["id"] or len(a["tokens"]) != 64
                or c["token"] != a["tokens"][0] or not 0 < c["seconds"] < a["seconds"]
                or not isfinite(a["seconds"])):
            raise ValueError("inconsistent one-token or full generation")
        if a["tokens"] != b["tokens"]:
            changed.append(a["id"])
        first += c["seconds"]
        full += a["seconds"]
    return dict(changed_sequences=changed, first_ms=first*1000/len(sample),
                estimated_decode_tokens_s=len(sample)*63/(full-first), wall_tokens_s=len(sample)*64/full)


def measure(rows, reference, prompts):
    if len(prompts) != 16:
        raise ValueError("expected 16 fixed prompts")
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


def selections(folder, prompts):
    import gzip
    lines = gzip.decompress((folder/"launches.txt.gz").read_bytes()).splitlines()
    launches = sorted(tuple(map(int, line.split())) for line in lines)
    if len(launches) != len(prompts)*36*4:
        raise ValueError("missing W8 projections")
    cache = {}
    end = 0
    for i, (_, ids, _) in enumerate(prompts):
        bucket = (len(ids)+31)//32
        rows = []
        for layer in range(36):
            counts = []
            for site, width in enumerate((96, 40, 304, 40)):
                start, stop, x, y, threads = launches[(i*36+layer)*4+site]
                if (start < end or stop <= start or (x, y) != (bucket, width)
                        or threads not in (64, 128)):
                    raise ValueError("unexpected kernel order or shape")
                end = stop
                counts.append(threads//32)
            rows.append(counts)
        if bucket not in cache:
            if rows[:6] != [[4]*4, [2]*4]*3 or rows[6:] != [[4]*4]*30:
                raise ValueError("unexpected tuning sequence")
            cache[bucket] = None
        else:
            if cache[bucket] is None:
                cache[bucket] = rows[0]
            if rows != [cache[bucket]]*36:
                raise ValueError("inconsistent cached selection")
    if None in cache.values():
        raise ValueError("missing cached-bucket replay")
    return cache


def check(folder, candidate="rc18"):
    prior = folder.parent/"channel"
    scores = baseline(prior)
    old = json.loads(load(folder.parent/"channel-prefill", "async"))
    files = json.loads(load(prior, "native"))["files"]
    prompts = fixture("native")
    tiles = folder if candidate == "rc18" else folder.parent/"tiles"
    worker = json.loads(load(tiles, "rc18"))["worker"]
    workers = dict(rc17=old["worker"], rc18=worker)
    folders = {"rc17": tiles, "rc18": tiles, "vllm": tiles, "rc19": folder.parent/"grouped-prefill",
               candidate: folder}
    if candidate == "rc20":
        workers["rc19"] = json.loads(load(folders["rc19"], "rc19"))["worker"]
    if candidate != "rc18":
        workers[candidate] = json.loads(load(folder, candidate))["worker"]
        if len(set(workers.values())) != len(workers):
            raise ValueError("expected distinct workers")
    if worker == old["worker"] or len(prompts) != 16:
        raise ValueError("unexpected worker or prompt count")

    def read(name, arm):
        data = json.loads(load(folders[arm], name))
        engine = "vllm" if arm == "vllm" else "native"
        version = "0.35.0" if engine == "vllm" else "MuxRT 0.2.0-"+arm
        if (data["files"] != files or data["version"] != version or data["engine"] != engine
                or data.get("worker") != workers.get(arm)):
            raise ValueError("different deployment")
        return data

    summary = {}
    for arm in (*workers, "vllm"):
        runs = []
        ref = json.loads(load(prior, "vllm" if arm == "vllm" else "native"))
        for suffix in (("",) if arm not in ("rc18", "vllm") else ("", "-b")):
            trials = read(arm+suffix, arm)["trials"]
            if len(trials) != (2 if arm == "rc17" else 3):
                raise ValueError("incomplete trials")
            runs.extend(measure(rows, ref["samples"][0], prompts) for rows in trials)
        summary[arm] = dict(trials=runs, median={k:median(r[k] for r in runs) for k in runs[0]})

    if candidate == "rc20":
        trace = read("profiled", candidate)
        first, second = trace["trials"]
        for trial in (first, second):
            measure(trial, json.loads(load(prior, "native"))["samples"][0], prompts)
        summary["warp_counts"] = selections(folder, [prompts[0], *prompts, *prompts])

    # FP32 vs BF16 KV and internal trace vs engine step events in this archive.
    gates = dict(matched_precision=False, matched_event_boundaries=False)
    for metric in ("prompt_tokens_s", "decode_tokens_s"):
        gates[metric] = summary[candidate]["median"][metric] > summary["vllm"]["median"][metric]
    labels = json.loads(load(prior, "labels"))
    for style, name, prior_name in (("plain", "plain", "native"), ("prefix", "quality", "native-prefix")):
        ref = json.loads(load(prior, prior_name))
        run = read(name, candidate)
        if candidate != "rc18":
            wall = compare_wall(run, ref["samples"][0])
            if wall["changed_sequences"]:
                raise ValueError("release continuation changed")
            summary[style+"_wall"] = wall
        if candidate in ("rc19", "rc20"):
            # Standalone workers with changed arithmetic. Never feed their
            # timings or quality into the release gates.
            cli = "rc18" if candidate == "rc19" else "rc20"
            trial = json.loads(load(folder, "experimental-"+name))
            if (trial["files"] != files or trial["engine"] != "native" or trial["panel"] != ref["panel"]
                    or trial["worker"] in workers.values() or trial["version"] != "MuxRT 0.2.0-"+cli
                    or trial["worker"] != json.loads(load(folder, "experimental-plain"))["worker"]):
                raise ValueError("unexpected experimental deployment")
            stats = compare_wall(trial, ref["samples"][0])
            changed = []
            correct = 0
            for question, a, b in zip(labels["rows"], trial["quality"], ref["quality"], strict=True):
                if a["id"] != question["id"]:
                    raise ValueError("changed experiment question")
                if a["token"] != b["token"]:
                    changed.append(a["id"])
                correct += a["token"] == labels["letters"][question["answer"]]
            stats.update(correct=correct, changed_answers=changed)
            if candidate == "rc20":
                stats["resident_mib"] = max(r["resident_mib"] for r in trial["samples"][0])
            summary[style+"_experimental"] = stats
        if (run["panel"] != ref["panel"] or any((a["id"], a["token"]) != (b["id"], b["token"])
                for a, b in zip(run["quality"], ref["quality"], strict=True))):
            raise ValueError("quality panel or prediction changed")
        counts = {k:scores[k][style]["correct"] for k in ("bf16", "vllm", "native")}
        summary[style+"_correct"] = counts
        suffix = "-prefix" if style == "prefix" else ""
        external = json.loads(load(prior, "vllm"+suffix))
        if candidate != "rc18" and style == "prefix":
            summary["vllm_prefix_wall"] = compare_wall(external, external["samples"][0])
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
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--candidate", choices=("rc18", "rc19", "rc20"), default="rc18")
    args = parser.parse_args()
    print(json.dumps(check(args.folder, args.candidate), indent=2))
