"""Require the integrated plugin to reproduce the frozen full-window outputs."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median

from check_joint import check as check_client
from check_layer_trace import fixture, read

WORKER = "030bcb40eed6dd3abd17e86007f7a36152ee401aed8c732eea9ee8d67eea3402"


def parts(run):
    return [run]+run["extra"]


def verify(root):
    client = root.parent/"joint-client"
    order = root.parent/"bf16-order"
    previous = check_client(client)
    if previous["changed"] or not previous["quality_pass"]:
        raise ValueError("reference accuracy changed")
    base = read(order, "joint-phase")
    full, fallback = [json.loads((root/(key+".json")).read_text()) for key in ("full","fallback")]
    if (fallback["chunk"]!=256 or full["context"]!=1024 or full["max_sessions"]!=2 or
            full!=dict(fallback,chunk=1024,resident_mib=full["resident_mib"])):
        raise ValueError("deployment limits changed")

    def run(name):
        data = read(root, name)
        if (data["engine"]!="native" or data["files"]!=base["files"] or
                data["version"]!="MuxRT 0.2.0-rc29" or data["worker"]!=WORKER):
            raise ValueError("unexpected build or checkpoint")
        return data

    panels = parts(run("panel"))
    refs = parts(read(client,"observe-panel"))+parts(read(order,"joint-panel"))
    for panel, ref in zip(panels,refs,strict=True):
        if panel["panel"]!=ref["panel"]:
            raise ValueError("different question panel")
        for row, other in zip(panel["quality"],ref["quality"],strict=True):
            if (row["id"],row["token"])!=(other["id"],other["token"]):
                raise ValueError("first-token divergence")

    seq = run("sequence")
    ref = read(client,"joint-sequence")
    if seq["panel"]!=ref["panel"] or len(seq["quality"])!=32:
        raise ValueError("different sequence test")
    for row, other in zip(seq["quality"],ref["quality"],strict=True):
        if row["id"]!=other["id"] or row["tokens"]!=other["tokens"]:
            raise ValueError("sequence divergence")

    timed = run("paired")
    if len(timed["samples"])!=2:
        raise ValueError("expected two trials")
    rates = []
    for first, rows in zip(timed["paired_first"],timed["samples"],strict=True):
        inputs = one = total = 0
        for a,b,c,(key,ids,_) in zip(first,rows,base["trials"][0],fixture("native"),strict=True):
            if (a["id"]!=key or b["id"]!=key or a["token"]!=c["tokens"][0] or
                    b["tokens"]!=c["tokens"] or not isfinite(b["seconds"]) or
                    not 0<a["seconds"]<b["seconds"]):
                raise ValueError("changed timed response or invalid client measurement")
            inputs += len(ids)
            one += a["seconds"]
            total += b["seconds"]
        rates.append(dict(first_ms=1000*one/16, prompt_tokens_s=inputs/one,
                          decode_tokens_s=1008/(total-one), wall_tokens_s=1024/total))
    result = {k:median(r[k] for r in rates) for k in rates[0]}
    external = previous["client"]["observe"]
    return dict(native=result, vllm=external,
                improvement={k:result[k]/external[k]-1 for k in ("prompt_tokens_s","decode_tokens_s")},
                resident_mib=max(r["resident_mib"] for batch in timed["samples"] for r in batch))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    print(json.dumps(verify(parser.parse_args().root),indent=2))
