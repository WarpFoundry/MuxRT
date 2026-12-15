"""Audit ordered BF16 projections and the full-reduction Qwen3-4B experiment."""
import argparse
from itertools import product
import json
from pathlib import Path

from check_matched_bf16 import audit, fixture, load, score


def probes(root):
    shapes = [(6144,2560),(2560,4096),(19456,2560),(2560,9728)]
    totals = {}
    for key in ("probe","full"):
        probe = json.loads((root/(key+".json")).read_text())
        if probe["reduced"] is not (key=="probe"):
            raise ValueError("unexpected torch reduction setting")
        expected = set(product(shapes,(33,65,128,156,207,256)))
        for row in probe["results"]:
            expected.remove(((row["cols"],row["width"]),row["rows"]))
            for mode in ("original","packed"):
                n = row[mode]["different"]
                if not 0<=n<=row["cols"]*row["rows"] or (n==0)!=(row[mode]["max_error"]==0):
                    raise ValueError("invalid projection comparison")
        if expected:
            raise ValueError("missing shapes")
        totals[key] = {mode:sum(r[mode]["different"] for r in probe["results"])
                       for mode in ("original","packed")}
    if totals["full"]["original"]:
        raise ValueError("ordered projection mismatch")
    return totals


def check(root):
    prior = root.parent/"matched-bf16"
    base = json.loads(load(prior,"external-a"))
    results = {"probes":probes(root)}
    panels = {arm:json.loads(load(root,arm+"-panel")) for arm in ("span","ordered","full")}
    for name in ("observe","ordered","full"):
        data = json.loads(load(root,name+"-phase"))
        external = name!="ordered"
        ref = dict(data,files=base["files"])
        if external:
            profile = data["runtime"]["reduction"]
            if (profile["bf16_reduced"] is not (name=="observe")
                    or data["version"]!=base["version"] or data["engine"]!="vllm"
                    or data["runtime"]!=dict(base["runtime"],reduction=profile)):
                raise ValueError("unexpected external profile")
            if name=="full" and panels["full"]["version"]!=dict(vllm=base["version"],kv_mib=288,
                    runtime=dict(data["runtime"],max_tokens=1)):
                raise ValueError("different scoring profile")
        else:
            if data["version"]!="MuxRT 0.2.0-rc20" or data["engine"]!="native":
                raise ValueError("unexpected native engine")
            ref["worker"] = panels[name]["worker"]
        results[name] = audit(data,external,ref,base["gpu"],fixture("native"))
    if any(p["files"]!=base["files"] for p in panels.values()):
        raise ValueError("model mismatch")
    scores = results["scores"] = {}
    for i,key in enumerate(("plain","prefix","held-plain","held-prefix")):
        labels = json.loads(load(root.parent/("half" if i>=2 else "channel"),
                                 "held-labels" if i>=2 else "labels"))
        group = {k:([p]+p["extra"])[i] for k,p in panels.items()}
        if any(r["panel"]!=labels[key.split("-")[-1]] for r in group.values()):
            raise ValueError("changed panel")
        scores[key] = {k:score(labels,r["quality"],group["full"]["quality"])["correct"]
                       for k,r in group.items()}
    results["quality_pass"] = all(s["ordered"]>=s["full"] for s in scores.values())
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.root),indent=2))
