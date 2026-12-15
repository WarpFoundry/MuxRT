"""Check phase and paired client timings for the same FP16/W8 artifact."""
import json
from pathlib import Path
from statistics import median
import sys

from check_channel_prefill import load
from check_half import check as quality
from check_phases import compare_wall, measure
from dual import fixture


def summarize(trials):
    return dict(trials=trials, median={k:median(t[k] for t in trials) for k in trials[0]})


def check(root):
    panels = quality(root)
    prompts = fixture("native")
    inputs = sum(len(ids) for _,ids,_ in prompts)
    result, latencies = {}, {}
    for arm in ("fit","external"):
        baseline = json.loads(load(root, arm+"-plain"))
        sample, = baseline["samples"]

        def read(suffix):
            data = json.loads(load(root, arm+"-"+suffix))
            if (data["engine"] != baseline["engine"] or data["files"] != baseline["files"]
                    or data.get("worker") != baseline.get("worker")):
                raise ValueError("unexpected engine, model or worker")
            return data

        phase = read("phase")
        if (len(phase["trials"]) != 3 or
                (arm=="fit" and phase["version"] != baseline["version"]) or
                (arm=="external" and (phase["dtype"] != "float16"
                                      or phase["version"] != baseline["version"]["vllm"]))):
            raise ValueError("unexpected direct timing configuration")
        direct = [measure(t,sample,prompts) for t in phase["trials"]]
        # Compare like inputs before aggregating. Never group by generated output.
        first, decode = [], []
        for trial in phase["trials"]:
            first.append([r["us"][0] for r in trial])
            decode.append([r["us"][-1]-r["us"][0] for r in trial])
        latencies[arm] = {"direct": (first,decode), "paired": ([],[])}
        paired = []
        for suffix in ("a","b"):
            data = read(suffix)
            if (data["model"] != baseline["model"] or data["panel"] != baseline["panel"]
                    or data["version"] != baseline["version"] or data["quality"] or len(data["samples"]) != 2):
                raise ValueError("unexpected paired timing configuration")
            for rows, first in zip(data["samples"], data["paired_first"], strict=True):
                stats = compare_wall(dict(samples=[rows], first=first), sample)
                if stats.pop("changed_sequences"):
                    raise ValueError("unstable generation")
                stats["prompt_tokens_s"] = inputs*1000/(len(prompts)*stats["first_ms"])
                latencies[arm]["paired"][0].append([r["seconds"] for r in first])
                latencies[arm]["paired"][1].append([r["seconds"]-t["seconds"] for r,t in zip(rows,first,strict=True)])
                paired.append(stats)
        result[arm] = dict(direct=summarize(direct), paired=summarize(paired))
    result["accuracy_pass"] = panels["fit"]["accuracy_pass"]
    for kind, decode in (("direct","decode_tokens_s"), ("paired","estimated_decode_tokens_s")):
        a,b = [result[arm][kind]["median"] for arm in ("fit","external")]
        gains = {k:a[k]/b[k]-1 for k in ("prompt_tokens_s",decode,"wall_tokens_s")}
        per_prompt = []
        for i,(key,ids,_) in enumerate(prompts):
            row = dict(id=key, inputs=len(ids))
            for j,metric in enumerate(("first", "decode")):
                native, external = [median(t[i] for t in latencies[arm][kind][j]) for arm in ("fit","external")]
                row[metric+"_gain"] = external/native-1
            per_prompt.append(row)
        result[kind+"_per_prompt"] = per_prompt
        result[kind+"_gain"] = gains
        result[kind+"_both_higher"] = gains["prompt_tokens_s"] > 0 and gains[decode] > 0
    return result


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
