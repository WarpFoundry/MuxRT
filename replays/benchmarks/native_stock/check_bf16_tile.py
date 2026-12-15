"""Check the register-tiled BF16 release against its prior kernels and outputs."""
from csv import DictReader
from itertools import product
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys

from check_channel_prefill import load
from check_phases import compare_wall, measure
from check_sensitivity import check as sensitivity
from dual import fixture


def kernels(root):
    shapes = [(2560,6144),(4096,2560),(2560,19456),(9728,2560)]
    expected = set(product(shapes,(17,58,96,120,178,207,245),(0,1),(0,1)))
    speedups = [[],[]]
    with (root/"kernels.csv").open() as stream:
        for r in DictReader(stream):
            width,out,n,c,res = [int(r[k]) for k in ("in","out","count","correct","residual")]
            expected.remove(((width,out),n,c,res))
            a,b = float(r["old_us"]),float(r["new_us"])
            if not all(isfinite(t) and t>0 for t in (a,b)):
                raise ValueError("invalid kernel time")
            speedups[c].append(a/b)
    if expected:
        raise ValueError("missing shapes")
    return [dict(corrected=bool(i), cases=len(values), faster=sum(x>1 for x in values),
                 median_speedup=median(values)) for i,values in enumerate(speedups)]


def check(root):
    prior = root.parent/"sensitivity"
    reference = sensitivity(prior)["results"]
    source = json.loads(load(root.parent/"bfprobe","native"))
    prompts = fixture("native")
    result = dict(kernels=kernels(root))
    workers = {source["worker"]}
    for arm,version in (("rc24","rc24"),("fast","rc20")):
        phase = json.loads(load(root, arm))
        if (phase["engine"] != "native" or phase["version"] != "MuxRT 0.2.0-"+version
                or phase["files"] != source["files"] or len(phase["trials"]) != 3
                or not phase["worker"] or phase["worker"] in workers):
            raise ValueError("unexpected phase configuration")
        workers.add(phase["worker"])
        ref = source["trials"][0] if arm=="rc24" else phase["trials"][0]
        trials = [measure(t,ref,prompts) for t in phase["trials"]]
        stats = result[arm] = {k:median(t[k] for t in trials) for k in trials[0]}
        stats["changed_sequences"] = sum(a["tokens"]!=b["tokens"] for a,b in
                                         zip(ref,source["trials"][0],strict=True))
        for control in ("native","vllm"):
            stats["gain_vs_"+control] = {k:stats[k]/reference[control][k]-1 for k in
                                         ("prompt_tokens_s","decode_tokens_s","wall_tokens_s")}

    old = json.loads(load(prior,"rc23-panel"))
    new = json.loads(load(root,"rc24-panel"))
    if (new["files"] != old["files"] or new["engine"] != "native" or new["model"] != old["model"]
            or new["version"] != "MuxRT 0.2.0-rc24" or new["worker"] != json.loads(load(root,"rc24"))["worker"]):
        raise ValueError("changed mixed model or worker")
    wall = compare_wall(new,old["samples"][0])
    if wall.pop("changed_sequences"):
        raise ValueError("mixed continuation changed")
    predictions = 0
    for a,b in zip([old]+old["extra"],[new]+new["extra"],strict=True):
        if a["panel"] != b["panel"]:
            raise ValueError("changed questions")
        for x,y in zip(a["quality"],b["quality"],strict=True):
            if (x["id"],x["token"]) != (y["id"],y["token"]):
                raise ValueError("mixed prediction changed")
            predictions += 1
    result["mixed"] = dict(predictions=predictions,**wall)
    return result


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
