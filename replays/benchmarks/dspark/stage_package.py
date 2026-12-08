"""Assemble a stage-bound variant of the qualified dense FP8 DSpark benchmark release."""

import argparse
import json
import os
from pathlib import Path
import shutil


def stage(source, destination, *, attention=None, buffer_draft=False):
    config = json.loads((source / "target/config.json").read_bytes())
    if config["model_type"] != "qwen3" or config.get("quantization_config", {}).get("quant_method") != "fp8":
        raise ValueError("this qualification package requires a dense Qwen3 FP8 checkpoint")
    manifest = json.loads((source / "muxrt_model.json").read_bytes())
    profiles = manifest["targets"]["cuda"]
    verifier = "masked_query_groups:bind_shared" if attention else "masked_query_groups:bind"
    bindings = (
        ("verify", "attention", "grouped-query", verifier, "attention.masked-query",
         {"dtype": "bf16", "layout": "grouped", "mask": "tree-or-causal"}),
        ("propose", "tree_projection", "projected-tree", "projected_tree:ProjectedTree",
         "dspark.projection-top-two", {"batch": "one", "output": "markov-top-two"}),
    )
    replacements = {"target.py": Path(__file__).with_name("target.py")}
    if attention:
        replacements["masked_query_groups.py"] = attention
    if buffer_draft:
        engine = Path(__file__).resolve().parents[3]
        replacements.update({"draft_cache.py": engine / "src/plugins/llm/decoding/draft_cache.py",
                             "dspark.py": engine / "src/plugins/llm/decoding/dspark.py"})
        if "draft_cache.py" not in manifest["files"]:
            manifest["files"].append("draft_cache.py")
        bindings += (("propose", "kv_cache", "bounded-draft", "draft_cache:DensePrefixCache",
                      "dspark.draft-kv", {"scope": "request", "layout": "dense", "crop": "prefix-length"}),)
    if not any(profile["profile"] == "dspark" for profile in profiles):
        raise ValueError("source requires the qualified DSpark profile")
    for profile in profiles:
        stages, providers, entrypoints = {}, {}, {}
        for phase, slot, ident, entrypoint, capability, attributes in bindings:
            if phase == "propose" and "speculative_decoding" not in profile:
                continue
            if slot == "tree_projection" and "projected_tree.py" not in manifest["files"]:
                continue
            module = entrypoint.split(":")[0] + ".py"
            if module not in profile.get("files", manifest["files"]):
                raise ValueError(f"{module} is missing from {profile['profile']}")
            contract = dict(name=capability, version=1, attributes=attributes)
            stages.setdefault(phase, {})[slot] = dict(requires=contract, provider=ident)
            providers[ident] = dict(offers=contract, devices=["cuda"])
            entrypoints[ident] = entrypoint
        profile.update(stage_composition=dict(stages=stages, providers=providers), stage_entrypoints=entrypoints)
    destination.mkdir()
    for name in manifest["files"]:
        output = destination / name
        output.parent.mkdir(parents=True, exist_ok=True)
        if name in replacements:
            shutil.copyfile(replacements[name], output)
        else:
            os.link(source / name, output)
    (destination / "muxrt_model.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--attention", type=Path, help="optional shared-row operator with a bind_shared entrypoint")
    parser.add_argument("--buffer-draft", action="store_true", help="bind a request-sized dense draft cache")
    args = parser.parse_args()
    stage(args.source, args.destination, attention=args.attention, buffer_draft=args.buffer_draft)
