"""Score W8 precision and attention variants against the same frozen prompts."""
import json
from pathlib import Path
import sys

from check_channel_prefill import load
from check_phases import check as phases, compare_wall
from dual import fixture


def check(root):
    prior = root.parent/"occupancy"
    channel = root.parent/"channel"
    baseline = phases(prior, "rc20")
    labels = json.loads(load(channel, "labels"))
    reference = json.loads(load(channel, "native"))
    inputs = sum(len(ids) for _, ids, _ in fixture("native"))
    result = {}
    workers = set()
    for arm in ("rc20", "kv", "projection", "both", "rounded", "tile", "corrected"):
        folder = prior if arm in ("rc20", "both") else root
        prefix = {"rc20":"", "both":"experimental-"}.get(arm, arm+"-")
        stats = result[arm] = {}
        worker = None
        for style, name in (("plain","plain"),("prefix","quality")):
            run = json.loads(load(folder, prefix+name))
            original = json.loads(load(prior, name))
            worker = worker or run["worker"]
            if (run["worker"] != worker or run["files"] != reference["files"]
                    or run["engine"] != "native" or run["version"] != "MuxRT 0.2.0-rc20"
                    or run["model"] != "Qwen3-4B" or run["panel"] != labels[style]):
                raise ValueError("changed deployment or question panel")
            wall = compare_wall(run, reference["samples"][0])
            answers = run["quality"]
            correct = invalid = changed = 0
            for item, a, b in zip(labels["rows"], answers, original["quality"], strict=True):
                if item["id"] != a["id"] or type(a["token"]) is not int:
                    raise ValueError("wrong question or answer format")
                choices = "ABCDEFGHIJ"[:item["choices"]]
                invalid += a["token"] not in [labels["letters"][c] for c in choices]
                correct += a["token"] == labels["letters"][item["answer"]]
                changed += a["token"] != b["token"]
            stats[style] = dict(**wall, correct=correct, invalid=invalid, changed=changed,
                                prompt_tokens_s=inputs*1000/(16*wall["first_ms"]),
                                resident_mib=max(r["resident_mib"] for r in run["samples"][0]),
                                quality_floor=max(baseline[style+"_correct"].values()))
        if not worker or worker in workers:
            raise ValueError("missing or reused worker")
        workers.add(worker)
        stats["accuracy_pass"] = all(s["correct"] >= s["quality_floor"] for s in stats.values())
    return result


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
