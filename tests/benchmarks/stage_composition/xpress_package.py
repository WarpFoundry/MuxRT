"""Bind the qualified dense XPress verifier while retaining the original ordinary target."""

import argparse
import json
import os
from pathlib import Path
import shutil

from tests.benchmarks.stage_composition.release_files import write_release


def stage(source, destination, axonmill, *, capture_choices=False):
    manifest = json.loads((source / "muxrt_model.json").read_bytes())
    config = json.loads((source / "target/config.json").read_bytes())
    spec = json.loads((source / "release.json").read_bytes())
    targets = manifest["targets"]["cuda"]
    target, = (t for t in targets
               if t.get("speculative_decoding", {}).get("options", {}).get("proposal_refiner") == "xpress")
    if (config["model_type"] != "qwen3" or config.get("quantization_config")
            or config.get("dtype", config.get("torch_dtype")) != "bfloat16"
            or not spec["fused_residual"] or not spec["graph_capacity"] or spec.get("sibling_count") or spec.get("continuation_length")):
        raise ValueError("this release fixture requires the qualified dense Qwen3 chain verifier")
    if capture_choices:
        options = target["speculative_decoding"]["options"]
        if not options.get("capture_refiner") or "xpress_refiner.py" not in manifest["files"]:
            raise ValueError("expected a captured XPress proposal graph")
        write_release(source, destination, axonmill / "axonmill/runtime", manifest, target,
                      {"xpress_refiner.py", "xpress_choices.py"})
        return
    contract = dict(name="dflash.target-verifier", version=1,
                    attributes=dict(layout="dense-kv", precision="bf16", commit="accepted-prefix"))
    provider = "shared-mask-residual"
    target.update(
        entrypoint="staged_target:load",
        stage_composition=dict(stages={"verify": {"target": dict(requires=contract, provider=provider)}},
                               providers={provider: dict(offers=contract, devices=["cuda"])}),
        stage_entrypoints={provider: "residual.dflash_dense:grouped_residual_verifier"},
    )
    sources = {"staged_target.py": axonmill / "evidence/dflash/target.py"}
    for module in ("dflash_dense", "dense_verifier", "eagle3_residual", "masked_query_groups",
                   "speculative_graph", "speculative_gdn"):
        sources[f"residual/{module}.py"] = axonmill / f"axonmill/runtime/{module}.py"
    if sources.keys() & set(manifest["files"]):
        raise ValueError("the source release already contains a staged verifier")
    destination.mkdir()
    for name in manifest["files"]:
        out = destination / name
        out.parent.mkdir(parents=True, exist_ok=True)
        os.link(source / name, out)
    for name, path in sources.items():
        out = destination / name
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, out)
    manifest["files"].extend(sources)
    if "files" in target:
        target["files"].extend(sources)
    (destination / "muxrt_model.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "destination", "axonmill"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--capture-choices", action="store_true", help="refresh only the captured XPress ranking code")
    args = parser.parse_args()
    stage(args.source, args.destination, args.axonmill, capture_choices=args.capture_choices)
