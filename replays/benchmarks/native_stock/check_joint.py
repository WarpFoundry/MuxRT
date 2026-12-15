"""Check a disjoint panel and client timings for the full-window BF16 candidate."""
import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
from statistics import median

from check_bf16_order import verify
from check_layer_trace import SUBJECTS, fixture, read, score


def check(root):
    order = root.parent/"bf16-order"
    trace = root.parent/"layer-trace"
    result = verify(order)["joint"]
    native = read(order, "joint-phase")
    external = read(trace, "observe-a")
    refs = {"joint": native, "observe": external}

    def run(name):
        data = read(root, name)
        ref = refs[name.split("-")[0]]
        version = ref["version"]
        if ref is external:
            version = dict(vllm=version, kv_mib=288, runtime=dict(ref["runtime"], max_tokens=1))
        if (data["files"] != ref["files"] or data["engine"] != ref["engine"]
                or data["version"] != version or data.get("worker") != ref.get("worker")):
            raise ValueError("different engine, model or settings")
        return data

    labels = read(root, "labels")
    rows = labels["rows"]
    ids = {q["id"] for q in rows}
    if len(ids)!=384 or Counter(q["subject"] for q in rows)!=dict.fromkeys(SUBJECTS, 64):
        raise ValueError("invalid question set")
    for folder, key in [("channel","labels"), ("half","held-labels"), ("layer-trace","fresh-labels")]:
        old = read(root.parent/folder, key)
        if (any(labels[k]!=old[k] for k in ("data","tokenizer","letters"))
                or ids.intersection(q["id"] for q in old["rows"])):
            raise ValueError("previously used questions or changed source")
    panels = {}
    for arm in refs:
        data = run(arm+"-panel")
        panels[arm] = [data]+data["extra"]
    for fmt, a, b in zip(("plain","prefix"), panels["joint"], panels["observe"], strict=True):
        if a["panel"]!=labels[fmt] or b["panel"]!=labels[fmt]:
            raise ValueError("changed panel")
        stats = score(labels,a["quality"],b["quality"])
        target = score(labels,b["quality"],b["quality"])["correct"]
        result["scores"]["new-"+fmt] = dict(gemm=stats["correct"], default=target,
            changed=stats["changed_from_bf16"], invalid=stats["invalid"])
        result["quality_pass"] &= stats["correct"]>=target
        result["changed"] += stats["changed_from_bf16"]

    sequences = zip(native["trials"][0], external["trials"][0], strict=True)
    result["common_prefix_lengths"] = [
        next((i for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"], strict=True))
              if x != y), 64) for a, b in sequences]
    client = result["client"] = {}
    for arm, ref in refs.items():
        runs = []
        for suffix in ("a","b"):
            data = run(arm+"-"+suffix)
            first = total = inputs = 0
            (ones,), (samples,) = data["paired_first"], data["samples"]
            for one, sample, source, (key, tokens, _) in zip(
                    ones, samples, ref["trials"][0], fixture("native"), strict=True):
                if (one["id"]!=key or sample["id"]!=key or sample["tokens"]!=source["tokens"]
                        or one["token"]!=source["tokens"][0] or not isfinite(sample["seconds"])
                        or not 0<one["seconds"]<sample["seconds"]):
                    raise ValueError("changed generation or invalid timing")
                inputs += len(tokens)
                first += one["seconds"]
                total += sample["seconds"]
            runs.append(dict(first_ms=first*1000/16, prompt_tokens_s=inputs/first,
                             decode_tokens_s=1008/(total-first), wall_tokens_s=1024/total))
        client[arm] = {k:median(r[k] for r in runs) for k in runs[0]}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(check(parser.parse_args().root), indent=2))
