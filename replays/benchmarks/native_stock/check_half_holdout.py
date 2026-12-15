"""Audit the second question panel using the unchanged fitted worker and BF16 reference."""
from collections import Counter
import json
from pathlib import Path
import sys

from channel_panel import SUBJECTS
from check_channel_prefill import load
from check_half import compare_answers, score
from check_half_rates import check as rates


def transitions(labels, original, candidate):
    def outcome(item, token):
        if token == labels["letters"][item["answer"]]:
            return "correct"
        choices = "ABCDEFGHIJ"[:item["choices"]]
        return "wrong" if token in [labels["letters"][c] for c in choices] else "invalid"

    changes = Counter()
    for item, a, b in zip(labels["rows"],original,candidate,strict=True):
        if a["token"] != b["token"]:
            changes[outcome(item,a["token"])+"_to_"+outcome(item,b["token"])] += 1
    return dict(sorted(changes.items()))


def check(root):
    timings = rates(root)
    previous = json.loads(load(root.parent/"channel","labels"))
    held = json.loads(load(root,"held-labels"))
    old = {r["id"] for r in previous["rows"]}
    ids = {r["id"] for r in held["rows"]}
    if (ids & old or len(ids) != 384 or len(held["rows"]) != 384
            or Counter(r["subject"] for r in held["rows"]) != {s:64 for s in SUBJECTS}
            or any(held[k] != previous[k] for k in ("data","letters","tokenizer"))):
        raise ValueError("holdout overlap or unexpected panel")
    result = {}
    for style in ("plain","prefix"):
        predictions = {}
        for arm in ("bf16","fit","external"):
            run = json.loads(load(root, f"held-{arm}-{style}"))
            if arm=="bf16":
                control = json.loads(load(root.parent/"decode", "rc22-plain"))
                control["files"] = json.loads(load(root.parent/"channel","bf16"))["files"]
            else:
                control = json.loads(load(root,arm+"-plain"))
            if (any(run.get(k) != control.get(k) for k in ("version","engine","worker","files","model"))
                    or run["panel"] != held[style] or run["samples"]):
                raise ValueError("changed worker, model, panel or run mode")
            predictions[arm] = run["quality"]
        stats = result[style] = {arm:score(held,answers,predictions["bf16"])
                                 for arm, answers in predictions.items()}
        for ref in ("bf16","external"):
            stats["vs_"+ref] = compare_answers(held,predictions["fit"],predictions[ref])
        stats["changed_answers_from_bf16"] = transitions(held,predictions["bf16"],predictions["fit"])
        stats["floor"] = max(stats["bf16"]["correct"],stats["external"]["correct"])
        stats["accuracy_pass"] = stats["fit"]["correct"] >= stats["floor"]
    result["accuracy_pass"] = all(result[s]["accuracy_pass"] for s in ("plain","prefix"))
    result["original_accuracy_pass"] = timings["accuracy_pass"]
    result["both_rates_higher"] = timings["direct_both_higher"] and timings["paired_both_higher"]
    result["observed_gates_pass"] = all(result[key] for key in
                                         ("accuracy_pass","original_accuracy_pass","both_rates_higher"))
    return result


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
