"""Audit wide BF16 kernels, phase measurements and independent first-token runs."""
from csv import DictReader
from itertools import product
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys

from check_channel_prefill import load
from check_placement import summary
from fused_boundaries import check as check_boundaries


def kernels(root):
    shapes = [(0,2560,6144),(0,4096,2560),(1,2560,9728),(0,9728,2560),
              (0,1024,4096),(0,2048,1024),(1,1024,3072),(0,3072,1024)]
    expected = set(product(shapes, (33,48,65,80,106,135,144,175,207,240,497)))
    results = {"eligible": [], "control": []}
    with (root/"kernels.csv").open() as stream:
        for row in DictReader(stream):
            shape = tuple(int(row[k]) for k in ("gated","input","output"))
            n = int(row["rows"])
            expected.remove((shape,n))
            a,b = float(row["standard_us"]),float(row["wide_us"])
            if not 0 < min(a,b) or not isfinite(a+b):
                raise ValueError("invalid projection times")
            results["eligible" if (n-1)%32<16 else "control"].append(a/b)
    if expected:
        raise ValueError("missing kernel measurements")
    return {k:dict(tested=len(v), faster=sum(x>1 for x in v), median_ratio=median(v))
            for k,v in results.items()}


def requests(runs, workers, ref):
    if [r["worker"] for r in runs] != list(workers+workers[::-1]):
        raise ValueError("unexpected worker order")
    by_worker = {worker:[] for worker in workers}
    for run in runs:
        if len(run["trials"]) != 6:
            raise ValueError("expected a warmup and five trials")
        for i,trial in enumerate(run["trials"]):
            for row,base in zip(trial,ref,strict=True):
                if (row["token"] != base["tokens"][0] or row["id"] != base["id"]
                        or row["inputs"] != base["inputs"]
                        or not 0 < row["first_us"] <= row["wall_us"] < float("inf")):
                    raise ValueError("invalid first token or timing")
            if i:
                by_worker[run["worker"]].append(trial)
    result = {}
    for key in ("first_us","wall_us"):
        for subset in ("all","eligible","other"):
            def include(r):
                n = r["inputs"]
                return subset=="all" or (subset=="eligible")==(n>32 and (n-1)%32<16)
            a,b = [median(sum(r[key] for r in t if include(r)) for t in samples)
                   for samples in by_worker.values()]
            total = sum(r["inputs"] for r in ref if include(r))
            result[key+"_"+subset] = dict(rc28=total*1e6/a,rc29=total*1e6/b,gain=a/b-1)
    return result


def check(root):
    result = {"kernels": kernels(root)}
    previous = root.parent/"host-affinity"
    worker = None
    for name,control,count in (("small","inherit-a",4),("large","inherit",3)):
        base = json.loads(load(previous,control))
        data = json.loads(load(root,name))
        if (data["files"]!=base["files"] or data["engine"]!="native"
                or data["version"]!="MuxRT 0.2.0-rc29" or not data["worker"]
                or data["worker"]==base["worker"] or len(data["trials"])!=count
                or worker and worker!=data["worker"]):
            raise ValueError("unexpected release or checkpoint")
        worker = data["worker"]
        ref = base["trials"][0]
        result[name] = summary(data["trials"],ref)
        result[name]["requests"] = requests(json.loads(load(root,name+"-abba")),
                                            [base["worker"],worker],ref)
    check_boundaries(json.loads(load(root,"boundaries")),base["worker"],worker)
    return result


if __name__=="__main__":
    print(json.dumps(check(Path(sys.argv[1])),indent=2))
