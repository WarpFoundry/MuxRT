"""Verify packed normalization kernels, original BF16 outputs and a rounding experiment."""
from csv import DictReader
from itertools import product
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys

from check_channel_prefill import load
from check_half import score
from check_phases import measure
from dual import fixture


def kernels(root):
    expected = set(product((0,1), (1024,2048,2560), (17,32,58,96,118,156,192,207,245,256,511)))
    ratios = {}
    with (root/"kernels.csv").open() as f:
        for row in DictReader(f):
            c,h,n = (int(row[k]) for k in ("correct","width","rows"))
            expected.remove((c,h,n))
            a,b = (float(row[k]) for k in ("separate_us","fused_us"))
            if not all(isfinite(x) and x>0 for x in (a,b)):
                raise ValueError("invalid kernel time")
            ratios.setdefault((h,c),[]).append(a/b)
    if expected:
        raise ValueError("missing kernel measurements")
    return [dict(width=h, corrected=bool(c), median_speedup=median(vals),
                 faster=sum(v>1 for v in vals)) for (h,c),vals in sorted(ratios.items())]


def check(root):
    prior = root.parent/"bf16-gate"
    previous = json.loads(load(prior,"rc25"))
    ref = previous["trials"][0]
    phase = json.loads(load(root,"rc26"))
    if (phase["engine"] != "native" or phase["version"] != "MuxRT 0.2.0-rc26"
            or phase["files"] != previous["files"] or len(phase["trials"]) != 3
            or not phase["worker"] or phase["worker"] == previous["worker"]):
        raise ValueError("wrong BF16 worker")
    out = dict(kernels=kernels(root))
    prompts = fixture("native")
    for name,data in (("rc25",previous),("rc26",phase)):
        trials = [measure(t,ref,prompts) for t in data["trials"]]
        out[name] = {k:median(t[k] for t in trials) for k in trials[0]}
    out["gain"] = {k:out["rc26"][k]/out["rc25"][k]-1
                   for k in ("prompt_tokens_s","decode_tokens_s","wall_tokens_s")}
    reference = json.loads(load(prior,"rc25-panel"))
    for arm,version in (("rc26","rc26"),("rounded","rc20")):
        run = json.loads(load(root,arm+"-panel"))
        if (run["engine"] != "native" or run["version"] != "MuxRT 0.2.0-"+version
                or run["files"] != phase["files"] or len(run["extra"]) != 3 or not run["worker"]
                or (arm=="rc26" and run["worker"] != phase["worker"])):
            raise ValueError("unexpected panel worker")
        values = out[arm+"_scores"] = []
        for i,(a,b) in enumerate(zip([reference]+reference["extra"],[run]+run["extra"],strict=True)):
            folder = root.parent/("half" if i>=2 else "channel")
            labels = json.loads(load(folder,"held-labels" if i>=2 else "labels"))
            if a["panel"] != b["panel"] or a["panel"] != labels["prefix" if i%2 else "plain"]:
                raise ValueError("wrong question set")
            stats = score(labels,b["quality"],a["quality"])
            if arm=="rc26" and stats["changed_from_bf16"]:
                raise ValueError("packed RMS changed an answer")
            values.append(stats)
    return out


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
