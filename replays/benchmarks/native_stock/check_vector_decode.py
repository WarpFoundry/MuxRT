"""Verify the two precision runs of a single dense CUDA worker."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median

from check_layer_trace import read, fixture
from check_full_window import parts
from check_phases import measure
from phase_bench import file_digest_ids


def tokens(seq):
    values = seq["tokens"]
    if len(values) != 64 or any(type(t) is not int or not 0 <= t < 151936 for t in values):
        raise ValueError("invalid continuation")
    return values


def timings(run, control):
    rates = []
    prompts = fixture("native")
    if len(prompts) != 16:
        raise ValueError("expected 16 prompts")
    for ones, batch in zip(run["paired_first"], run["samples"], strict=True):
        count = first = total = 0
        for a,b,c,(key,ids,_) in zip(ones,batch,control,prompts,strict=True):
            if (a["id"] != key or b["id"] != key or c["id"] != key or tokens(b) != tokens(c)
                    or a["token"] != c["tokens"][0] or not isfinite(b["seconds"])
                    or not 0 < a["seconds"] < b["seconds"]):
                raise ValueError("changed timed response or invalid paired timing")
            count += len(ids)
            first += a["seconds"]
            total += b["seconds"]
        rates.append(dict(prompt=count/first, decode=len(batch)*63/(total-first),
                          first_ms=first*1000/len(batch), end_to_end=len(batch)*64/total))
    if len(rates) != 3:
        raise ValueError("expected three paired trials")
    return {key:median(r[key] for r in rates) for key in rates[0]}


def phases(root, mode, client, external, gpu):
    prompts = fixture("native")
    rates = {}
    for engine, ref in (("native",client), ("vllm",external)):
        data = read(root, mode+"-"+engine+"-phase")
        if (data["files"] != ref["files"] or data["engine"] != engine
                or data["input_sha256"] != file_digest_ids(prompts) or data["gpu"] != gpu
                or not gpu or len(gpu) != 1 or not gpu[0].get("device_sha256") or len(data["trials"]) != 2):
            raise ValueError("phase inputs, device or worker changed")
        if engine == "native":
            if data["version"] != ref["version"] or data["worker"] != ref["worker"]:
                raise ValueError("native phase build changed")
        else:
            runtime = dict(ref["version"]["runtime"],max_tokens=64)
            if data["version"] != ref["version"]["vllm"] or data["runtime"] != runtime:
                raise ValueError("external phase settings changed")
        samples = [measure(rows, client["samples"][0], prompts) for rows in data["trials"]]
        rates[engine] = {k:median(row[k] for row in samples) for k in samples[0]}
    rates["speedup"] = {k:rates["native"][k]/rates["vllm"][k]-1
                        for k in ("prompt_tokens_s","decode_tokens_s","wall_tokens_s")}
    return rates


def check(root):
    root = root.resolve()
    controls = Path(__file__).resolve().parents[2]/"evidence/agent-mix"
    result = {}
    gpu = read(root, "bf16-native-phase")["gpu"]
    worker = read(root, "bf16-paired")["worker"]
    for mode, folder, prefix in [("bf16","joint-client","observe"), ("nvfp4","split-decode","vllm")]:
        seq = read(controls/folder, prefix+"-sequence")
        base = read(controls/folder, prefix+("-a" if mode=="bf16" else "-paired"))
        ref = read(root, mode+"-vllm")
        if (base["engine"] != "vllm" or seq["engine"] != "vllm" or ref["engine"] != "vllm" or ref["files"] != base["files"] or ref["version"] != base["version"]
                or ref["panel"] != base["panel"] or seq["files"] != ref["files"] or seq["version"] != ref["version"]):
            raise ValueError("different comparison engine, artifact or settings")

        def native(key):
            data = read(root,mode+"-"+key)
            if (data["files"] != ref["files"] or data["engine"] != "native" or data["worker"] != worker
                    or data["version"] != "MuxRT 0.2.0-rc29"):
                raise ValueError("changed native worker or model")
            return data

        paired = native("paired")
        if paired["panel"] != ref["panel"]:
            raise ValueError("timing panel changed")
        control = base["samples"][0]
        a, b = timings(paired,control), timings(ref,control)
        answers = native("sequence")
        if answers["panel"] != seq["panel"] or len(answers["quality"]) != 32:
            raise ValueError("different sequence prompts")
        for x,y in zip(answers["quality"],seq["quality"],strict=True):
            if x["id"] != y["id"] or tokens(x) != tokens(y):
                raise ValueError("changed 64-token answer")
        sources = ([("joint-client","observe-panel"), ("layer-trace","observe-panel"),
                    ("layer-trace","fresh-observe")] if mode=="bf16" else [("split-decode","vllm-panel")])
        known = []
        for directory, name in sources:
            data = read(controls/directory, name)
            if (data["engine"] != "vllm" or data["files"] != ref["files"] or data["version"] != ref["version"]):
                raise ValueError("incompatible archived choice reference")
            known.extend(parts(data))
        current = parts(native("panel"))
        if len(current) != 8:
            raise ValueError("wrong number of choice panels")
        panels = {item["panel"]:item["quality"] for item in current}
        if len(panels) != 8 or len({r["panel"] for r in known}) != 8:
            raise ValueError("expected eight panels")
        for panel in known:
            if len(panel["quality"]) != 384:
                raise ValueError("missing choices")
            for x,y in zip(panels[panel["panel"]],panel["quality"],strict=True):
                if (x["id"],x["token"]) != (y["id"],y["token"]):
                    raise ValueError("different first-token answers")
        result[mode] = dict(native=a, vllm=b, speedup={k:a[k]/b[k]-1 for k in ("prompt","decode")},
                            exact_continuations=len(control)+len(answers["quality"]), exact_choices=8*384,
                            phases=phases(root,mode,paired,ref,gpu))
        item = result[mode]
        item["both_stages_faster"] = (all(v > 0 for v in item["speedup"].values()) and
                                      all(item["phases"]["speedup"][k] > 0
                                          for k in ("prompt_tokens_s","decode_tokens_s")))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(check(parser.parse_args().root),indent=2))
