"""Qualify the same greedy prediction provider in two staged CUDA verifier releases."""

import argparse
import json
import os
from pathlib import Path
import shutil


def declare_prediction(target, module):
    composition = target["stage_composition"]
    verify = composition["stages"]["verify"]
    contract = dict(name="verifier.greedy-token", version=1, attributes=dict(
        head="dense-bf16-linear", batch="one", ties="first-index"))
    key = "graph-tiled-argmax"
    verify["prediction"] = dict(requires=contract, provider=key)
    composition["providers"][key] = dict(offers=contract, devices=["cuda"])
    target["stage_entrypoints"][key] = ".".join(module.with_suffix("").parts) + ":bind"


def stage(source, destination, axonmill):
    manifest = json.loads((source / "muxrt_model.json").read_bytes())
    config = json.loads((source / "target/config.json").read_bytes())
    if config["model_type"] != "qwen3":
        raise ValueError("this qualification fixture requires a Qwen3 target")
    target, = (row for row in manifest["targets"]["cuda"] if "speculative_decoding" in row)
    composition = target["stage_composition"]
    verify = composition["stages"]["verify"]
    runtime = axonmill / "axonmill/runtime"
    adapter = target["speculative_decoding"]["entrypoint"]
    if adapter == "dflash_block:bind" and verify["target"]["provider"] == "shared-mask-residual":
        graph_root = Path("residual")
        modules = ("dense_verifier", "speculative_graph", "dflash_dense")
        loader = axonmill / "evidence/dflash/target.py"
    elif adapter == "dspark:bind" and verify["attention"]["provider"] == "grouped-query":
        graph_root = Path(".")
        modules = ("dense_verifier", "speculative_graph", "dense_tree_verifier")
        loader = Path(__file__).resolve().parents[1] / "dspark/target.py"
    else:
        raise ValueError("expected a qualified staged XPress or DSpark verifier")

    replacements = {str(graph_root / (name + ".py")): runtime / (name + ".py") for name in modules}
    provider_module = graph_root / "greedy_graph_head.py"
    additions = {str(provider_module): runtime / provider_module.name, "prediction_target.py": loader}
    files = manifest["files"]
    if not replacements.keys() <= set(files) or additions.keys() & set(files) or "prediction" in verify:
        raise ValueError("the source must be a staged verifier without a prediction provider")
    declare_prediction(target, provider_module)
    target["entrypoint"] = "prediction_target:load"

    destination.mkdir()
    for name in files:
        out = destination / name
        out.parent.mkdir(parents=True, exist_ok=True)
        if name in replacements:
            shutil.copyfile(replacements[name], out)
        else:
            os.link(source / name, out)
    for name, implementation in additions.items():
        shutil.copyfile(implementation, destination / name)
    files.extend(additions)
    if "files" in target:
        target["files"].extend(additions)
    (destination / "muxrt_model.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "destination", "axonmill"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    stage(args.source, args.destination, args.axonmill)
