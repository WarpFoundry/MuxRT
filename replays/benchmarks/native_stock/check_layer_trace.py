"""Compare the frozen reciprocal RoPE worker with two BF16 reduction settings."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from channel_panel import SUBJECTS
from check_matched_bf16 import audit, fixture, load, score


WORKER = "be1b8d3818d7085e0749c0b7e5a2cb5e711f275eb8119a949f121a2cc5c8743a"


def read(folder, name):
    return json.loads(load(folder, name))


def check(root):
    prior = root.parent / "column-order"
    base = read(prior, "full-phase")
    rates = {}
    refs = {}
    for arm in ("native", "full", "observe"):
        ref = read(root, "native-a") if arm == "native" else read(prior, arm+"-phase")
        if arm == "native":
            if ref["worker"] != WORKER or ref["version"] != "MuxRT 0.2.0-rc20":
                raise ValueError("different candidate")
        elif ref["runtime"]["reduction"]["bf16_reduced"] is not (arm == "observe"):
            raise ValueError("wrong reduction mode")
        refs[arm] = ref
        runs = []
        for suffix in ("a", "b"):
            run = read(root, arm+"-"+suffix)
            if run.get("runtime") != ref.get("runtime"):
                raise ValueError("changed runtime")
            runs.append(audit(run, arm != "native", dict(ref, files=base["files"]),
                              base["gpu"], fixture("native")))
        rates[arm] = {k: median(r[k] for r in runs) for k in runs[0]}

    seen = set()
    scores = {}
    for group, folder, name, index in (
            ("dev", root.parent/"channel", "labels", 0),
            ("held", root.parent/"half", "held-labels", 2),
            ("fresh", root, "fresh-labels", 0)):
        labels = read(folder, name)
        ids = {r["id"] for r in labels["rows"]}
        if (len(ids) != 384 or ids & seen or
                Counter(r["subject"] for r in labels["rows"]) != dict.fromkeys(SUBJECTS, 64)):
            raise ValueError("overlapping or unbalanced panels")
        seen.update(ids)
        meta = [labels[k] for k in ("data", "tokenizer", "letters")]
        if group == "dev":
            expected = meta
        if meta != expected:
            raise ValueError("different dataset or tokenizer")
        for i, fmt in enumerate(("plain", "prefix"), index):
            group_scores = scores[group+"-"+fmt] = {}
            for arm, ref in refs.items():
                if group == "fresh":
                    panel = read(root, "fresh-"+arm)
                else:
                    panel = read(prior if arm == "full" else root, arm+"-panel")
                version = ref["version"]
                if arm != "native":
                    version = dict(vllm=version, kv_mib=288, runtime=dict(ref["runtime"], max_tokens=1))
                part = ([panel]+panel["extra"])[i]
                if (panel["files"] != base["files"] or panel["version"] != version
                        or panel.get("worker") != ref.get("worker") or part["panel"] != labels[fmt]):
                    raise ValueError("panel does not match timed configuration")
                group_scores[arm] = score(labels, part["quality"], part["quality"])["correct"]
    passed = {arm: all(s["native"] >= s[arm] for s in scores.values())
              and all(rates["native"][k] > rates[arm][k] for k in ("prompt_tokens_s", "decode_tokens_s"))
              for arm in ("full", "observe")}
    return dict(rates=rates, scores=scores, passed=passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(check(parser.parse_args().root), indent=2))
