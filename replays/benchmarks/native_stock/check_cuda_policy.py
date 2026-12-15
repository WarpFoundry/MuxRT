"""Check device plans and paired release outputs for grouped attention."""
from csv import DictReader
from itertools import product
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys

from check_channel_prefill import load
from check_half import score
from check_phases import compare_wall, measure
from dual import fixture


def kernels(path):
    shapes = [(128,32,8), (128,16,2), (128,16,8), (64,9,3), (64,16,4)]
    expected = set(product(shapes,(0,768),(2,4,8,16,32,58,96,156,192,256)))
    results = {}
    with path.open() as stream:
        for row in DictReader(stream):
            d,h,k,offset,n,g,u,start,sms,active,regs,shared = (
                int(row[key]) for key in ("dim","heads","kv","offset","rows","group","unroll",
                                          "min_tokens","sms","blocks_per_sm","registers","shared_bytes"))
            expected.remove(((d,h,k),offset,n))
            group = next(i for i in (4,3,2) if h//k%i==0)
            threshold = max(4,(sms*g+h-1)//h)
            if g==4:
                threshold = min(16,threshold)
            a,b = float(row["static_us"]),float(row["planned_us"])
            if (g!=group or u not in (2,4) or start!=threshold or min(sms,active,regs)<=0
                    or shared!=4*g*16*(d+2) or not all(isfinite(t) and t>0 for t in (a,b))):
                raise ValueError("invalid device plan or timing")
            entry = results.setdefault(f"{d}/{h}/{k}",dict(plan=[g,u,start,sms,active,regs,shared],ratios=[]))
            if entry["plan"]!=[g,u,start,sms,active,regs,shared]:
                raise ValueError("inconsistent launch profile")
            if n>=start and (h//k%4!=0 or n<16 or g!=4 or u!=4):
                entry["ratios"].append(a/b)
    if expected:
        raise ValueError("missing attention cases")
    for entry in results.values():
        ratios = entry.pop("ratios")
        entry.update(changed=len(ratios), faster=sum(x>1 for x in ratios),
                     median_speedup=median(ratios) if ratios else None)
    return results


def check(root):
    out = {tag:kernels(root/(tag+".csv")) for tag in ("initial","kernels")}
    prompts = fixture("native")
    previous = json.loads(load(root.parent/"bf16-rounding","rc26"))
    old = json.loads(load(root,"rc26"))
    new = json.loads(load(root,"rc27"))
    flagship = json.loads(load(root,"flagship"))
    if (old["worker"]!=previous["worker"] or new["worker"]!=flagship["worker"]
            or new["worker"]==old["worker"] or not new["worker"]
            or old["files"]["tokenizer.json"]!=previous["files"]["tokenizer.json"]):
        raise ValueError("wrong worker or tokenizer")
    panels = {}
    for name,data in (("rc26",old),("rc27",new),("matched",json.loads(load(root,"matched"))),
                      ("flagship",flagship)):
        external = name=="matched"
        version = "0.35.0" if external else "MuxRT 0.2.0-"+("rc26" if name=="rc26" else "rc27")
        engine = "vllm" if external else "native"
        source = previous if name=="flagship" else old
        if (data["version"]!=version or data["engine"]!=engine or len(data["trials"])!=3
                or data["files"]!=source["files"]
                or external and (data["dtype"]!="bfloat16" or data["kv_mib"]!=224)):
            raise ValueError("unexpected phase data")
        ref = (data if external else source)["trials"][0]
        trials = [measure(t,ref,prompts) for t in data["trials"]]
        out[name] = {k:median(t[k] for t in trials) for k in trials[0]}
        if name=="flagship":
            continue
        run = json.loads(load(root,name+"-panel"))
        if (run["engine"]!=engine or run["files"]!=data["files"] or len(run["extra"])!=3
                or run.get("worker")!=data.get("worker")
                or run["version"]!=(dict(vllm=version,kv_mib=224) if external else version)):
            raise ValueError("unexpected panel worker")
        wall = compare_wall(run,ref)
        if wall.pop("changed_sequences"):
            raise ValueError("split generation changed")
        out[name]["wall"] = wall
        panels[name] = [run]+run["extra"]
    for name in ("rc26","matched"):
        out["gain_vs_"+name] = {k:out["rc27"][k]/out[name][k]-1 for k in
                                ("prompt_tokens_s","decode_tokens_s","wall_tokens_s")}
    for i,key in enumerate(("plain","prefix","held-plain","held-prefix")):
        folder = root.parent/("half" if i>=2 else "channel")
        labels = json.loads(load(folder,"held-labels" if i>=2 else "labels"))
        if any(p[i]["panel"]!=labels["prefix" if i%2 else "plain"] for p in panels.values()):
            raise ValueError("changed questions")
        stats = out[key] = {name:score(labels,p[i]["quality"],panels["rc26"][i]["quality"])
                            for name,p in panels.items()}
        if stats["rc27"]["changed_from_bf16"]:
            raise ValueError("new attention plan changed predictions")
    return out


if __name__=="__main__":
    print(json.dumps(check(Path(sys.argv[1])),indent=2))
