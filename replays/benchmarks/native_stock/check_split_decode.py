"""Check the full FP4 comparison, including all panels and post-stop tokens."""
import argparse
import json
from pathlib import Path

from check_nvfp4 import verify, read, score


def check(root, model, profile):
    result = verify(root, model, profile)
    sweep = json.loads((root/"sweep.json").read_text())
    if (sweep["lengths"] != 1024 or sweep["elements"] != 1024*32*128
            or sweep["mismatches"] or sweep["failed_lengths"]):
        raise ValueError("incomplete attention comparison")
    if result["prefix_lengths"] != [64]*16:
        raise ValueError("timed continuations changed")
    for a,b in zip(*(read(root, e+"-sequence")["quality"] for e in ("native","vllm")), strict=True):
        if a["tokens"] != b["tokens"]:
            raise ValueError("different generated sequence")

    def index(panel):
        data = [panel]+panel["extra"]
        if len(data) != 8 or len({p["panel"] for p in data}) != 8:
            raise ValueError("expected eight distinct prompt sets")
        return {p["panel"]:p["quality"] for p in data}

    native, reference = [index(read(root, e+"-panel")) for e in ("native","vllm")]
    base = index(read(root.parent/"full-window", "panel"))
    scores = result["panels"] = {}
    seen = set()
    for folder, key in (("channel","labels"), ("half","held-labels"),
                        ("layer-trace","fresh-labels"), ("joint-client","labels")):
        labels = read(root.parent/folder, key)
        ids = {r["id"] for r in labels["rows"]}
        if len(ids) != 384 or ids & seen:
            raise ValueError("missing or overlapping questions")
        seen.update(ids)
        for fmt in ("plain","prefix"):
            digest = labels[fmt]
            stats = score(labels, native[digest], reference[digest])
            if stats["changed_from_bf16"]:
                raise ValueError(f"NVFP4 prediction differs on {folder} {fmt}")
            scores[folder+"-"+fmt] = dict(fp4=stats["correct"], invalid=stats["invalid"],
                                           bf16=score(labels,base[digest],base[digest])["correct"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root","model","profile"):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.root,args.model,args.profile),indent=2))
