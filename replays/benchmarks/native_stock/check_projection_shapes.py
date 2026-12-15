"""Validate the controlled down-projection tactic change, preserving original controls."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path

from check_prefill_boundaries import ROOT, WORKERS, check_steps
from check_rms_trees import CACHE, audit, inputs, schedule
from check_staggered import read, score
from staggered_panel import quality_rows
from tokenizers import Tokenizer

DATA = ROOT/"gemm"/"ablation"
SIZES = [320, 319, 288, 267, 266, 258, 257, 256, 255, 159, 156, 128, 127, 114, 35, 7]


def projections(name, expected):
    run = read(DATA, name)
    cache = run["cache"]
    reference = read(ROOT/"320"/"quality", "nvfp4-quality-vllm-320")
    if (not run["managed"] or run["sizes"] != SIZES or len(run["layers"]) != 36
            or any(run[k] != reference[k] for k in ("files", "gpu")) or run["vllm"] != reference["version"]
            or (cache["hits"], cache["misses"], cache["skipped"]) != (3456, 0, 0)):
        raise ValueError("incomplete managed replay")
    sites = (("self_attn", ("q", "k", "v"), 6144, 2560), ("self_attn", ("o",), 2560, 4096),
             ("mlp", ("gate", "up"), 19456, 2560), *[("mlp", ("down",), 2560, 9728)]*3)
    samples = iter(cache["samples"])
    totals = [0]*6
    for layer, rows in enumerate(run["layers"]):
        for j, (site, (module, parts, n, k)) in enumerate(zip(rows, sites, strict=True)):
            names = [f"model.layers.{layer}.{module}.{p}_proj" for p in parts]
            if (site["names"] != names or (site["n"], site["k"]) != (n, k)
                    or site["gated"] != (j >= 4) or site["separate"] != (j == 5)):
                raise ValueError("incorrect projection")
            for m, counts in zip(SIZES, site["counts"], strict=True):
                if layer == 0:
                    sample = next(samples)
                    if (sample["status"] != "hit" or sample["source"] not in ("managed", "memory")
                            or sample["input_shapes"][:2] != [[m, k//2], [k//2, n]]
                            or sample["runner"] != "CutlassFp4GemmRunner"):
                        raise ValueError("cache lookup mismatch")
                    if j >= 3 and 128 < m <= 256 and int(sample["selected_tactic"]) != expected:
                        raise ValueError("wrong down-projection selection")
                codes, scales, delta, native_drift, external_drift = counts
                if native_drift or (j < 5 and (codes or scales or delta != external_drift)):
                    raise ValueError("unexpected packing or projection discrepancy")
                if j < 5 and delta and not (j >= 3 and expected == 19 and 128 < m <= 256):
                    raise ValueError("unexpected mismatch outside measured bucket")
                totals[j] += delta
    if next(samples, None) is not None or not totals[5]:
        raise ValueError("invalid separate activation control")
    print(name, totals)
    return cache["samples"]


def check(model):
    a = projections("original", 19)
    b = projections("alternative", 12)
    changed = 0
    for left, right in zip(a, b, strict=True):
        if left != right:
            if (left["selected_tactic"] != "19" or right != dict(left, selected_tactic="12")
                    or left["input_shapes"][1] != [4864, 2560]):
                raise ValueError("unrelated selection changed")
            changed += 1
    if changed != 12:
        raise ValueError("unexpected number of changed lookup samples")
    for folder, width, replacement in ((DATA, 4864, 12), (DATA/"output", 2048, 8)):
        record = json.loads((folder/"change.json").read_text())
        if (record["original"] != 19 or record["alternative"] != replacement
                or f"((256, {width}), ({width}, 2560)" not in record["key"]
                or record["before"] == record["after"]):
            raise ValueError("unexpected cache intervention")
    tokenizer = Tokenizer.from_file(str(model/"tokenizer.json"))
    for task in ("quality", "holdout"):
        tasks = quality_rows(model, holdout=task == "holdout")
        panel = schedule(model, True) if task == "quality" else inputs(model)
        _, native = audit("nvfp4", "quality-final", panel, candidate=ROOT/"320"/task,
                          worker=WORKERS[320], request_cap=320, fill=True)
        for folder in (ROOT/"320", DATA, DATA/"output"):
            path = folder/task
            raw = gzip.decompress((path/"nvfp4-quality-vllm-320.json.gz").read_bytes())
            profile = json.loads((CACHE/"fresh-320.json").read_text())
            profile["run_sha256"] = sha256(raw).hexdigest()
            if json.loads((path/"profile.json").read_text()) != profile:
                raise ValueError("different AOT artifact")
            changed = check_steps(json.loads(raw), panel, 320)
            _, ref = audit("nvfp4", "quality-vllm-320", panel, controls=path)
            differences = [(i, j) for i, (trial, control) in enumerate(zip(native, ref, strict=True))
                           for j in (0, 1) if trial[j][0] != control[j][0]]
            before, _ = score(tokenizer, *tasks, native)
            after, _ = score(tokenizer, *tasks, ref)
            if folder == DATA/"output" and (changed or differences or before != after):
                raise ValueError("residual first-token drift with both alternative projections")
            print(task, folder.name, "solo changes", changed, "different first tokens", differences,
                  "scores", list(map(sum, after)), "same grades", before == after)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    check(parser.parse_args().model)
