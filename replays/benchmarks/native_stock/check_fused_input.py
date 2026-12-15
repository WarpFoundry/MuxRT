"""Verify packed SwiGLU and last-layer trimming against both arithmetic controls."""
import argparse
import json
from pathlib import Path
from statistics import median

from check_channel_prefill import load
from check_phases import compare_wall, measure
from check_w8_arithmetic import check as precision
from dual import fixture
from fused_boundaries import check as check_boundaries


def check(root, readout=False):
    prior = root.parent/"precision"
    release = "rc22" if readout else "rc21"
    if readout:
        prior = root.parent/"fused-input"
        scores = check(prior)
        controls = (("fast","fast",prior,"fast-"), (release,"rc21",prior,"rc21-"))
        old_phase = load(prior,"rc21-phase")
    else:
        scores = precision(prior)
        controls = (("fast","corrected",prior,"corrected-"),
                    (release,"rc20",root.parent/"occupancy",""))
        old_phase = load(root.parent/"occupancy","rc20")
    channel = root.parent/"channel"
    prompts = fixture("native")
    inputs = sum(len(ids) for _, ids, _ in prompts)
    control = json.loads(load(channel, "vllm"))
    files = control["files"]
    result, refs = {}, {"vllm":control["samples"][0]}
    workers = {"vllm":None}
    versions = {"vllm":dict(vllm="0.35.0", kv_mib=288), "fast":"MuxRT 0.2.0-rc20",
                release:"MuxRT 0.2.0-"+release}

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

    for arm, source, folder, prefix in controls:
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

    boundaries = json.loads(load(root, "boundaries"))
    check_boundaries(boundaries, json.loads(old_phase)["worker"], workers[release])
    if readout:
        external = json.loads(load(root, "external"))
        if (external["engine"] != "vllm" or external["version"] != versions["vllm"]["vllm"]
                or external["files"] != files or len(external["trials"]) != 3):
            raise ValueError("unexpected external trace")
        trials = [measure(t, refs["vllm"], prompts) for t in external["trials"]]
        ref = result["vllm_phase_median"] = {k:median(t[k] for t in trials) for k in trials[0]}
        for arm in ("fast", release):
            stats = result[arm]["phase_median"]
            result[arm]["phase_gain"] = {k:stats[k]/ref[k]-1 for k in
                                         ("prompt_tokens_s","decode_tokens_s","wall_tokens_s")}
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
    if readout:
        for arm in ("fast", release):
            gains = result[arm]["phase_gain"]
            result[arm]["both_rates_higher"] = all(
                gains[k] > 0 for k in ("prompt_tokens_s","decode_tokens_s"))
        result["paired_rates_higher"] = all(result[k+"_gain"] > 0 for k in
                                             ("prompt_tokens_s","estimated_decode_tokens_s"))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--readout", action="store_true")
    args = parser.parse_args()
    print(json.dumps(check(args.folder, args.readout), indent=2))
