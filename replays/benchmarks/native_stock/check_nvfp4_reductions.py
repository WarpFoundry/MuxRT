"""Compare fresh and cached vLLM builds with the deployed NVFP4 worker."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

from tokenizers import Tokenizer

from check_staggered import ROOT, audit, schedule, score
import sequence_panel
import warehouse

BASE = ROOT.parent/"staggered"
CACHE = BASE/"nvfp4-reductions"
WORKER = "7a219ccb6977d1fb239f899ed090acf352dbf84299002b1f43db02373b7d7357"


def fingerprint(folder, arm, cap, name):
    record = json.loads((CACHE/f"{arm}-{cap}.json").read_text())
    raw = gzip.decompress((folder/f"nvfp4-{name}.json.gz").read_bytes())
    if sha256(raw).hexdigest() != record["run_sha256"]:
        raise ValueError("profile belongs to a different replay")
    specs = record["reductions"]
    for spec in specs.values():
        if (spec["target"] != dict(backend="cuda", arch=120, warp_size=32)
                or spec["warp_size"] != 32 or spec["num_warps"] not in (8, 16)):
            raise ValueError("unexpected RMS reduction target")
    for digest in [record["cache_key"], record["artifact_sha256"], *(v["hash"] for v in specs.values())]:
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("invalid compiler fingerprint")
    stem = "triton_red_fused_fused_add_rms_norm_scaled_fp4_quant_"
    return record["cache_key"], [specs[stem+str(i)]["num_warps"] for i in range(2)]


def check(model):
    panel = schedule(model, True)
    checkpoint = json.loads(gzip.decompress((BASE/"full-cache/nvfp4-quality-final.json.gz").read_bytes()))
    if sha256((model/"tokenizer.json").read_bytes()).hexdigest() != checkpoint["files"]["tokenizer.json"]:
        raise ValueError("wrong tokenizer")
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    short = sequence_panel.prepare(model, warehouse.PROFILE)["rows"]
    lookup = warehouse.prepare(model)["rows"]*2
    _, native = audit("nvfp4", "quality-final", panel, candidate=BASE/"full-cache", worker=WORKER)
    baseline, texts = score(tokenizer, short, lookup, native)
    report = {"native": list(map(sum, baseline))}
    for cap in (0, 128, 320):
        name = "quality-vllm" + ("" if cap == 128 else f"-{cap}")
        for arm, folder in (("original", BASE), ("fresh", CACHE)):
            key, warps = fingerprint(folder, arm, cap, name)
            _, pairs = audit("nvfp4", name, panel, controls=folder)
            correct, answers = score(tokenizer, short, lookup, pairs)
            entry = dict(warps=warps, scores=list(map(sum, correct)))
            entry["lost_by_native"] = [
                [item["id"] for i, item in enumerate(tasks) if correct[j][i] and not baseline[j][i]]
                for j, tasks in enumerate((short, lookup))]
            entry["different_answers_vs_native"] = [
                sum(x != y for x, y in zip(a, b, strict=True))
                for a, b in zip(texts, answers, strict=True)]
            if arm == "original":
                saved_key, previous = key, pairs
            else:
                if key != saved_key:
                    raise ValueError("different compilation cache keys")
                entry["changed_first_tokens_vs_original"] = [
                    sum(a[j][0] != b[j][0] for a, b in zip(previous, pairs, strict=True))
                    for j in range(2)]
            report[f"{arm}-{cap}"] = entry
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.model), ensure_ascii=False, indent=2))
