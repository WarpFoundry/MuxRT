"""Compare end-to-end timing with and without compact host placement."""
from math import ceil
import json
from pathlib import Path
from statistics import median
import sys

from check_channel_prefill import load
from check_phases import measure
from dual import fixture
from fused_boundaries import check as check_boundaries


def summary(trials,ref):
    prompts = fixture("native")
    metrics = [measure(t,ref,prompts) for t in trials]
    out = {k:median(t[k] for t in metrics) for k in metrics[0]}
    gaps = sorted((b-a)/1000 for trial in trials for r in trial for a,b in zip(r["us"],r["us"][1:]))
    out["intervals"] = len(gaps)
    for p in (50,90,99):
        out[f"p{p}_gap_ms"] = gaps[ceil(len(gaps)*p/100)-1]
    return out


def check(root):
    previous = root.parent/"cuda-policy"
    result = {}
    worker = json.loads(load(root,"inherit-a"))["worker"]
    if not worker:
        raise ValueError("missing worker")
    for key,prior,parts,count in (("small","rc27",("-a","-b"),2),("large","flagship",("",),3)):
        base = json.loads(load(previous,prior))
        model = result[key] = {}
        for mode in ("inherit","compact"):
            trials = []
            sets = []
            for suffix in parts:
                data = json.loads(load(root,mode+suffix))
                if (data["files"]!=base["files"] or data["worker"]!=worker or data["engine"]!="native"
                        or data["version"]!="MuxRT 0.2.0-rc28" or len(data["trials"])!=count):
                    raise ValueError("unexpected release or model")
                cpus = data["placement"]
                a,b = cpus["launcher"],cpus["service"]
                if (cpus["mode"]!=mode or not b or not set(b)<=set(a)
                        or (a!=b if mode=="inherit" else len(b)!=1)):
                    raise ValueError("unexpected service CPU affinity")
                sets.append(b)
                trials.extend(data["trials"])
            model[mode] = summary(trials,base["trials"][0])
            model[mode]["cpus"] = sets
        model["change"] = {k:model["compact"][k]/model["inherit"][k]-1 for k in
                           ("prompt_tokens_s","decode_tokens_s","wall_tokens_s","p99_gap_ms")}
    check_boundaries(json.loads(load(root,"boundaries")),base["worker"],worker)
    return result


if __name__=="__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
