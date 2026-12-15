"""Compare precision experiments without changing the frozen first-token accuracy floors."""
import json
from pathlib import Path
import sys

from check_channel import check as channel
from check_channel_prefill import load
from check_phases import compare_wall
from dual import fixture


def compare_answers(labels, native, external):
    changed = wins = losses = 0
    for item, a, b in zip(labels["rows"],native,external,strict=True):
        if item["id"] != a["id"] or item["id"] != b["id"]:
            raise ValueError("different question order")
        answer = labels["letters"][item["answer"]]
        changed += a["token"] != b["token"]
        wins += a["token"] == answer != b["token"]
        losses += b["token"] == answer != a["token"]
    return dict(changed=changed,native_only_correct=wins,external_only_correct=losses)


def score(questions, answers, reference):
    correct = invalid = changed = 0
    for item, a, b in zip(questions["rows"],answers,reference,strict=True):
        if item["id"] != a["id"] or type(a["token"]) is not int or item["id"] != b["id"]:
            raise ValueError("unexpected quality output")
        choices = "ABCDEFGHIJ"[:item["choices"]]
        invalid += a["token"] not in [questions["letters"][c] for c in choices]
        correct += a["token"] == questions["letters"][item["answer"]]
        changed += a["token"] != b["token"]
    return dict(correct=correct, invalid=invalid, changed_from_bf16=changed)


def check(root):
    prior = root.parent/"channel"
    baseline = channel(prior)
    labels = json.loads(load(prior, "labels"))
    weights = json.loads((root/"weights.json").read_text())
    bf16, original, fitted = weights["files"]
    if (bf16 != json.loads(load(prior,"bf16"))["files"]
            or original != json.loads(load(prior,"native"))["files"] or fitted == original
            or set(fitted) != set(original) or any(fitted[f] != original[f] for f in fitted if f.endswith(".json"))
            or weights["matrices"] != 252 or weights["weights"] != 3633315840):
        raise ValueError("unexpected source, artifact or layout")
    prompts = fixture("native")
    inputs = sum(len(ids) for _,ids,_ in prompts)
    results, workers = {}, {}
    for arm in ("fast","proj","kv","both","original","fit","external"):
        external = arm in ("external","original")
        expected = fitted if arm in ("fit","external") else original
        version = dict(vllm="0.35.0",kv_mib=288,dtype="float16") if external else "MuxRT 0.2.0-rc20"
        stats = results[arm] = {}
        folder = root.parent/"decode" if arm=="fast" else root
        reference = None
        for style, suffix in (("plain","plain"),("prefix","quality")):
            run = json.loads(load(folder, arm+"-"+suffix))
            if (run["engine"] != ("vllm" if external else "native") or run["version"] != version
                    or run["files"] != expected or run["panel"] != labels[style]
                    or run["model"] != "Qwen3-4B"):
                raise ValueError(f"unexpected deployment or panel {arm}")
            if not external:
                key = "both" if arm=="fit" else arm
                if not run["worker"] or run["worker"] != workers.setdefault(key,run["worker"]):
                    raise ValueError("inconsistent worker")
            reference = reference or run["samples"][0]
            wall = compare_wall(run, reference)
            if wall.pop("changed_sequences") or [r["id"] for r in reference] != [k for k,_,_ in prompts]:
                raise ValueError("unstable generation or changed timing panel")
            wall["prompt_tokens_s"] = inputs*1000/(16*wall["first_ms"])
            ref = json.loads(load(prior, "bf16" if style=="plain" else "bf16-prefix"))
            stats[style] = dict(**score(labels,run["quality"],ref["quality"]), **wall)
    if len(set(workers.values())) != 4:
        raise ValueError("expected four native implementations")
    for arm, ref in (("both","original"),("fit","external")):
        floors = {style:max(baseline["bf16"][style]["correct"], baseline["vllm"][style]["correct"],
                            results[ref][style]["correct"]) for style in ("plain","prefix")}
        for style, suffix in (("plain","plain"),("prefix","quality")):
            a, b = [json.loads(load(root, k+"-"+suffix))["quality"] for k in (arm,ref)]
            results[arm][style]["vs_vllm"] = compare_answers(labels, a, b)
        results[arm]["floors"] = floors
        results[arm]["accuracy_pass"] = all(results[arm][s]["correct"]>=n for s,n in floors.items())
    return results


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
