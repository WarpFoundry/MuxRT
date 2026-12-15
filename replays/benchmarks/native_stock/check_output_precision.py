"""Check BF16 rounding experiments against both frozen first-token references."""
from csv import DictReader
from math import isfinite
from pathlib import Path
from statistics import median
import json
import sys

from check_channel_prefill import load
from check_half import compare_answers, score
from check_phases import measure
from dual import fixture


def check(root):
    base = root.parent/"bf16-gate"
    ref = json.loads(load(base,"rc25-panel"))
    external = json.loads(load(base,"external-panel"))
    if external["files"]!=ref["files"] or external["version"]!=dict(vllm="0.35.0",kv_mib=288):
        raise ValueError("unexpected reference")
    workers = set()
    results = {}
    for name in ("rounded","align","matched","graph","probability"):
        run = json.loads(load(root.parent/"bf16-rounding","rounded-panel") if name=="rounded"
                         else load(root,name))
        if (run["version"]!="MuxRT 0.2.0-rc20" or run["engine"]!="native"
                or run["files"]!=ref["files"] or len(run["extra"])!=3
                or not run["worker"] or run["worker"] in workers):
            raise ValueError("unexpected worker or checkpoint")
        workers.add(run["worker"])
        stats = results[name] = {}
        for i,key in enumerate(("plain","prefix","held-plain","held-prefix")):
            labels = json.loads(load(root.parent/"half","held-labels") if i>=2
                                else load(root.parent/"channel","labels"))
            group = [([a]+a["extra"])[i] for a in (run,ref,external)]
            if (len(labels["rows"])!=384 or
                    any(p["panel"]!=labels[key.split("-")[-1]] for p in group)):
                raise ValueError("different panel")
            answers,native,other = [p["quality"] for p in group]
            row = stats[key] = score(labels,answers,native)
            row["vs_vllm"] = compare_answers(labels,answers,other)
            row["floor"] = max(score(labels,b,native)["correct"] for b in (native,other))
        stats["pass"] = all(row["correct"]>=row["floor"] for row in stats.values())
    with (root/"attention.csv").open() as stream:
        rows = list(DictReader(stream))
    if [int(r["rows"]) for r in rows]!=[16,33,58,65,128,135,156,192,207,256,512]:
        raise ValueError("changed benchmark lengths")
    ratios = []
    for row in rows:
        a,b = float(row["full_us"]),float(row["rounded_us"])
        if not (0<a and 0<b and isfinite(a+b)):
            raise ValueError("invalid attention times")
        ratios.append(a/b)
    results["attention"] = dict(faster=sum(r>1 for r in ratios),median_speedup=median(ratios))
    phase = json.loads(load(root,"graph-phase"))
    graph = json.loads(load(root,"graph"))
    if (len(phase["trials"])!=3 or any(phase[k]!=graph[k] for k in
                                      ("engine","version","files","worker"))):
        raise ValueError("different graph timing build")
    reference = phase["trials"][0]
    for row,first in zip(reference,graph["first"],strict=True):
        if row["id"]!=first["id"] or row["tokens"][0]!=first["token"]:
            raise ValueError("inconsistent first token across generation lengths")
    trials = [measure(t,reference,fixture("native")) for t in phase["trials"]]
    results["phase"] = {k:median(t[k] for t in trials) for k in trials[0]}
    return results


if __name__=="__main__":
    print(json.dumps(check(Path(sys.argv[1])),indent=2))
