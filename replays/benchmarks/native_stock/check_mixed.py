"""Compare BF16 and mixed W8 phase traces, checking the shared artifact and all four panels."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

from check_channel_prefill import load
from check_half import compare_answers, score
from check_half_holdout import check as prior
from check_phases import compare_wall, measure
from dual import fixture


def check(root, *, restored=None):
    half = root.parent/"half"
    channel = root.parent/"channel"
    prior(half)
    bf = json.loads(load(channel,"bf16"))
    bf_worker = json.loads(load(root.parent/"decode","rc22-plain"))["worker"]
    config = load(root,"config")
    q = json.loads(config)
    if restored is None:
        restored = [f"model.layers.{i}.self_attn.{k}_proj" for i in (0,35) for k in "qkvo"]
    names = ["lm_head"]+sorted(restored)
    if q["quantization_config"]["ignore"] != names:
        raise ValueError("wrong projection list")
    q["quantization_config"]["ignore"] = ["lm_head"]
    if q != json.loads(load(channel,"config")):
        raise ValueError("changed configuration")
    mixed = json.loads(load(root,"mixed-phase"))
    files = mixed["files"]
    if (files["config.json"] != sha256(config).hexdigest() or files["tokenizer.json"] != bf["files"]["tokenizer.json"]
            or not mixed["worker"] or mixed["worker"] == json.loads(load(half,"fit-plain"))["worker"]):
        raise ValueError("unexpected checkpoint or worker")

    prompts = fixture("native")
    result = {}
    panels = {}
    for arm in ("native","vllm","mixed","external"):
        alt = arm in ("mixed","external")
        external = arm in ("external","vllm")
        folder = root if alt else root.parent/"bfprobe"
        data = json.loads(load(folder,arm+"-phase" if alt else arm))
        engine = "vllm" if external else "native"
        worker = None if external else mixed["worker"] if alt else bf_worker
        version = "0.35.0" if external else "MuxRT 0.2.0-rc20" if alt else "MuxRT 0.2.0-rc22"
        if (data["files"] != (files if alt else bf["files"]) or data.get("worker") != worker
                or data["engine"] != engine or data["version"] != version or len(data["trials"]) != 3
                or external and data["dtype"] != ("float16" if alt else "bfloat16")):
            raise ValueError("wrong phase run")
        trials = [measure(t,data["trials"][0],prompts) for t in data["trials"]]
        result[arm] = {k:median(t[k] for t in trials) for k in trials[0]}
        if alt:
            run = json.loads(load(root,arm+"-panel"))
            expected = dict(vllm=version,kv_mib=288,dtype="float16") if external else version
            if (run["version"] != expected or run["engine"] != engine or run["files"] != files
                    or run.get("worker") != worker or run["samples"] or len(run["extra"]) != 3):
                raise ValueError("wrong panel run")
            panels[arm] = [run]+run["extra"]
    release = json.loads(load(root,"rc23-panel"))
    if (release["engine"] != "native" or release["version"] != "MuxRT 0.2.0-rc23"
            or not release["worker"] or release["worker"] in (bf_worker,mixed["worker"])
            or release["files"] != files or len(release["extra"]) != 3
            or [r["id"] for r in release["samples"][0]] != [k for k,_,_ in prompts]):
        raise ValueError("unexpected release deployment")
    panels["rc23"] = [release]+release["extra"]
    wall = compare_wall(release,release["samples"][0])
    wall.pop("changed_sequences")
    wall["prompt_tokens_s"] = sum(len(ids) for _,ids,_ in prompts)*1000/(16*wall["first_ms"])
    result["rc23_split"] = wall
    for a,b in (("native","vllm"),("mixed","external")):
        result[a+"_gain"] = {k:result[a][k]/result[b][k]-1 for k in
                             ("prompt_tokens_s","decode_tokens_s","wall_tokens_s")}
    for i,key in enumerate(("plain","prefix","held-plain","held-prefix")):
        style = key.split("-")[-1]
        labels = json.loads(load(half,"held-labels") if i>=2 else load(channel,"labels"))
        ref = json.loads(load(half,"held-bf16-"+style) if i>=2 else load(channel,"bf16-prefix" if i else "bf16"))
        w8 = json.loads(load(half,"held-fit-"+style if i>=2 else "fit-quality" if i else "fit-plain"))
        if any(v[i]["panel"] != labels[style] for v in panels.values()):
            raise ValueError("panel digest mismatch")
        native, external = (panels[k][i]["quality"] for k in ("mixed","external"))
        stats = result[key] = {name:score(labels, answers, ref["quality"]) for name,answers in
                              (("native",native),("external",external),("bf16",ref["quality"]),("w8",w8["quality"]))}
        stats["rc23"] = score(labels, panels["rc23"][i]["quality"], ref["quality"])
        stats["vs_vllm"] = compare_answers(labels,native,external)
        stats["floor"] = max(stats[k]["correct"] for k in ("bf16","external","w8"))
        stats["rc23_pass"] = stats["rc23"]["correct"] >= stats["floor"]
        stats["pass"] = stats["native"]["correct"] >= stats["floor"]
    result["accuracy_pass"] = all(result[k]["pass"] for k in ("plain","prefix","held-plain","held-prefix"))
    return result


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
