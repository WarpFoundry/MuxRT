"""Audit external calibration records and replay the mixed-worker comparisons."""
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import mean, median
import json
import sys

from check_channel_prefill import load
from check_mixed import check as mixed


def calibration(root):
    records = json.loads(load(root,"sensitivity"))
    prompts = json.loads((root/"prompts.json").read_bytes())
    names = json.loads((root/"chosen.json").read_bytes())
    budget = json.loads((root.parent/"bfprobe/tensors.json").read_bytes())["extra_tensor_bytes"]
    tensors = json.loads((root/"tensors.json").read_bytes())
    if len(set(prompts)) != 16 or len(prompts) != 16 or len(records) != 144 or len(set(names)) != len(names):
        raise ValueError("incomplete calibration")
    layout = {
        "qkv": [("self_attn.q",4096,2560),("self_attn.k",1024,2560),("self_attn.v",1024,2560)],
        "out": [("self_attn.o",2560,4096)],
        "gate_up": [("mlp.gate",9728,2560),("mlp.up",9728,2560)],
        "down": [("mlp.down",2560,9728)]
    }
    selected, boundary = [], []
    for i,record in enumerate(records):
        layer, group = i//4, list(layout)[i%4]
        modules = [f"model.layers.{layer}.{key}_proj" for key,_,_ in layout[group]]
        cost = sum(rows*(cols-2)-16 for _,rows,cols in layout[group])
        if (record["layer"] != layer or record["group"] != group or record["names"] != modules
                or record["bytes"] != cost or len(record["kl"]) != len(prompts)
                or any(not isfinite(x) or x < -1e-6 for x in record["kl"])):
            raise ValueError("invalid projection measurement")
        if set(names).intersection(modules):
            selected.append(i)
        if layer in (0,35) and group in ("qkv","out"):
            boundary.append(i)
    if (sorted(names) != sorted(k for i in selected for k in records[i]["names"])
            or tensors["extra_tensor_bytes"] != sum(records[i]["bytes"] for i in selected)
            or tensors["extra_tensor_bytes"] > budget or tensors["restored"] != len(names)):
        raise ValueError("inconsistent budget or split group")
    omitted = json.loads((root/"omitted.json").read_bytes())
    if len(omitted)!=len(prompts):
        raise ValueError("missing leave-one-out trials")
    counts = Counter()
    for ids in omitted:
        if (not ids or len(set(ids)) != len(ids) or any(not 0 <= i < len(records) for i in ids)
                or sum(records[i]["bytes"] for i in ids) > budget):
            raise ValueError("invalid omission record")
        counts.update(ids)
    details = [dict(layer=records[i]["layer"],group=records[i]["group"],
                    mean_kl=mean(records[i]["kl"]),median_kl=median(records[i]["kl"]),
                    retained=counts[i]) for i in selected]
    return names, dict(budget=budget, bytes=tensors["extra_tensor_bytes"], groups=details,
                       boundary_sum=sum(mean(records[i]["kl"]) for i in boundary),
                       selected_sum=sum(mean(records[i]["kl"]) for i in selected),
                       unchanged_selections=omitted.count(selected))


def check(root):
    names, stats = calibration(root)
    boundary = root.parent/"bfprobe"
    previous = mixed(boundary)
    candidate = mixed(root, restored=names)
    for key in ("mixed-phase","rc23-panel"):
        if json.loads(load(root,key))["worker"] != json.loads(load(boundary,key))["worker"]:
            raise ValueError("worker changed")
    full = json.loads((root/"combined.json").read_bytes())
    combined = {}
    for name in ("fitted","boundary","selected"):
        row = full[name]
        if (len(row["kl"]) != 16 or not 0 <= row["changes"] <= 16
                or any(not isfinite(x) or x < -1e-12 for x in row["kl"])):
            raise ValueError("invalid combined comparison")
        combined[name] = dict(mean_kl=mean(row["kl"]),median_kl=median(row["kl"]),changes=row["changes"])
    diff = {k:candidate[k]["native"]["correct"]-previous[k]["native"]["correct"]
            for k in ("plain","prefix","held-plain","held-prefix")}
    return dict(calibration=stats,combined=combined,change_vs_boundary=diff,results=candidate)


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
