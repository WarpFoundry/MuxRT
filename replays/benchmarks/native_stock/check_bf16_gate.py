"""Audit BF16 timing and accuracy on the same checkpoint and a separate tile-size probe."""
import argparse
import json
from pathlib import Path
from statistics import median

from check_channel_prefill import load
from check_half import compare_answers, score
from check_phases import compare_wall, measure
from dual import fixture


def check(root):
    prompts = fixture("native")
    prior = root.parent/"bf16-tile"
    source = json.loads(load(prior,"rc24"))
    result, panels, traces = {}, {}, {}
    for arm, version in (("rc25","MuxRT 0.2.0-rc25"), ("fast","MuxRT 0.2.0-rc20"), ("external","0.35.0")):
        data = json.loads(load(root,arm))
        traces[arm] = data
        run = json.loads(load(root,arm+"-panel"))
        external = arm == "external"
        engine = "vllm" if external else "native"
        expected = dict(vllm=version,kv_mib=288) if external else version
        if (data["version"] != version or run["version"] != expected or len(data["trials"]) != 3
                or any(a["engine"] != engine or a["files"] != source["files"] for a in (run,data))
                or data.get("worker") != run.get("worker") or len(run["extra"]) != 3
                or (data.get("dtype") != "bfloat16" if external else not data["worker"])):
            raise ValueError("changed engine, model or precision")
        ref = (data if external else source if arm == "rc25" else json.loads(load(prior,"fast")))["trials"][0]
        trials = [measure(t,ref,prompts) for t in data["trials"]]
        stats = result[arm] = {k:median(t[k] for t in trials) for k in trials[0]}
        stats["first_ms_trials"] = [t["first_ms"] for t in trials]
        stats["wall"] = compare_wall(run,ref)
        if stats["wall"].pop("changed_sequences"):
            raise ValueError("changed continuation in separate timing run")
        panels[arm] = [run]+run["extra"]
    for arm in ("fast","rc25"):
        new, base = result[arm], result["external"]
        gains = new["gains"] = {k:new[k]/base[k]-1 for k in
                                ("prompt_tokens_s","decode_tokens_s","wall_tokens_s")}
        gains["split_prompt"] = base["wall"]["first_ms"]/new["wall"]["first_ms"]-1
        gains["split_decode"] = new["wall"]["estimated_decode_tokens_s"]/base["wall"]["estimated_decode_tokens_s"]-1
        new["timing_pass"] = min(gains.values()) > 0
        new["accuracy_pass"] = True

    for i,key in enumerate(("plain","prefix","held-plain","held-prefix")):
        style = key.split("-")[-1]
        folder = root.parent/("half" if i>=2 else "channel")
        labels = json.loads(load(folder,"held-labels" if i>=2 else "labels"))
        previous = json.loads(load(folder,"held-bf16-"+style if i>=2 else "bf16-prefix" if i else "bf16"))
        if any(p[i]["panel"] != labels[style] for p in panels.values()):
            raise ValueError("changed panel")
        answers = {a:p[i]["quality"] for a,p in panels.items()}
        stats = result[key] = {a:score(labels,q,previous["quality"]) for a,q in answers.items()}
        if stats["rc25"]["changed_from_bf16"]:
            raise ValueError("corrected BF16 predictions changed")
        floor = max(stats[a]["correct"] for a in ("external","rc25"))
        for arm in ("fast","rc25"):
            stats[arm]["vs_external"] = compare_answers(labels,answers[arm],answers["external"])
            result[arm]["accuracy_pass"] &= stats[arm]["correct"] >= floor
    wide = traces["wide"] = json.loads(load(root,"wide"))
    fast = traces["fast"]
    if (wide["engine"] != "native" or wide["version"] != fast["version"]
            or not wide["worker"] or wide["worker"] == fast["worker"]
            or wide["files"] != source["files"] or len(wide["trials"]) != 3):
        raise ValueError("unexpected 64-row probe")
    trials = [measure(t,fast["trials"][0],prompts) for t in wide["trials"]]
    result["wide"] = {k:median(t[k] for t in trials) for k in trials[0]}
    for arm in ("fast","wide","rc25"):
        def medians(name):
            for rows in zip(*traces[name]["trials"],strict=True):
                yield (median(r["us"][0] for r in rows),
                       median(r["us"][-1]-r["us"][0] for r in rows))
        pairs = list(zip(medians(arm),medians("external"),strict=True))
        result[arm]["faster_prompts"] = sum(a[0]<b[0] for a,b in pairs)
        result[arm]["faster_decodes"] = sum(a[1]<b[1] for a,b in pairs)
        result[arm]["by_input_length"] = sorted(
            (len(ids), round(100*(b[0]/a[0]-1),2))
            for (_,ids,_),(a,b) in zip(prompts,pairs,strict=True))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--require-win", choices=("rc25","fast"),
                        help="fail unless both timing methods improve and every accuracy floor holds")
    args = parser.parse_args()
    results = check(args.root)
    print(json.dumps(results, indent=2))
    if args.require_win:
        arm = results[args.require_win]
        if not (arm["timing_pass"] and arm["accuracy_pass"]):
            raise SystemExit("Speed and accuracy requirements not met")
