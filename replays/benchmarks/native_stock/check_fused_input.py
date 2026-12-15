"""Verify packed SwiGLU and last-layer trimming against both arithmetic controls."""
import json
from pathlib import Path
from statistics import median
import sys

from check_channel_prefill import load
from check_phases import compare_wall, measure
from check_w8_arithmetic import check as precision
from dual import fixture
from fused_boundaries import check as check_boundaries


def check(root):
    prior = root.parent/"precision"
    scores = precision(prior)
    channel = root.parent/"channel"
    prompts = fixture("native")
    inputs = sum(len(ids) for _, ids, _ in prompts)
    control = json.loads(load(channel, "vllm"))
    files = control["files"]
    result, refs = {}, {"vllm":control["samples"][0]}
    workers = {"vllm":None}
    versions = {"vllm":dict(vllm="0.35.0", kv_mib=288), "fast":"MuxRT 0.2.0-rc20",
                "rc21":"MuxRT 0.2.0-rc21"}

    def wall(run, arm):
        stats = compare_wall(run, refs[arm])
        if stats.pop("changed_sequences"):
            raise ValueError("continuation changed")
        stats["prompt_tokens_s"] = inputs*1000/(len(prompts)*stats["first_ms"])
        return stats

    def read(arm, name):
        data = json.loads(load(root, arm+"-"+name))
        if (data["files"] != files or data["model"] != "Qwen3-4B"
                or data["engine"] != ("vllm" if arm=="vllm" else "native")
                or data["version"] != versions[arm] or data.get("worker") != workers[arm]):
            raise ValueError("unexpected checkpoint or worker")
        return data

    for arm, source, folder, prefix in (("fast", "corrected", prior, "corrected-"),
                                        ("rc21", "rc20", root.parent/"occupancy", "")):
        summary = result[arm] = {}
        workers[arm] = json.loads(load(root, arm+"-phase"))["worker"]
        for style, name in (("plain","plain"), ("prefix","quality")):
            baseline = json.loads(load(folder, prefix+name))
            run = read(arm, name)
            refs[arm] = baseline["samples"][0]
            if (run["worker"] == baseline["worker"] or run["panel"] != baseline["panel"]
                    or any((a["id"],a["token"]) != (b["id"],b["token"])
                           for a,b in zip(run["quality"], baseline["quality"], strict=True))):
                raise ValueError("worker unchanged or panel predictions changed")
            summary[style] = dict(**wall(run, arm), correct=scores[source][style]["correct"])
        summary["accuracy_pass"] = scores[source]["accuracy_pass"]
        phase = json.loads(load(root, arm+"-phase"))
        if (phase["version"] != versions[arm] or phase["engine"] != "native"
                or phase["files"] != files or len(phase["trials"]) != 3):
            raise ValueError("unexpected phase comparison")
        trials = [measure(trial, refs[arm], prompts) for trial in phase["trials"]]
        summary["phase_median"] = {k:median(t[k] for t in trials) for k in trials[0]}

    boundary_workers = dict(rc20=json.loads(load(root.parent/"occupancy","rc20"))["worker"],
                            rc21=workers["rc21"])
    boundaries = json.loads(load(root, "boundaries"))
    check_boundaries(boundaries, boundary_workers)
    result["queued_prefills"] = sum(2 in r["widths"] for r in boundaries["queued"]["results"].values())
    for arm in ("fast", "vllm"):
        trials = []
        for suffix in ("a", "b"):
            run = read(arm, suffix)
            if (run["panel"] != control["panel"] or run["quality"] or len(run["samples"]) != 2):
                raise ValueError("unexpected paired workload")
            for sample, first in zip(run["samples"], run["paired_first"], strict=True):
                trials.append(wall(dict(samples=[sample],first=first),arm))
        result[arm+"_paired"] = dict(trials=trials, median={k:median(t[k] for t in trials) for k in trials[0]})
    for key in ("prompt_tokens_s", "estimated_decode_tokens_s", "wall_tokens_s"):
        result[key+"_gain"] = result["fast_paired"]["median"][key]/result["vllm_paired"]["median"][key]-1
    return result


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
