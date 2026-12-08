"""Bind the qualified dense XPress verifier while retaining the original ordinary target."""

import argparse
import json
import os
from pathlib import Path
import shutil

from replays.benchmarks.stage_composition.release_files import write_release


def stage(source, destination, axonmill, *, capture_choices=False, capture_gate=False):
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
    if capture_choices or capture_gate:
        options = target["speculative_decoding"]["options"]
        if not options.get("capture_refiner") or "xpress_refiner.py" not in manifest["files"]:
            raise ValueError("expected a captured XPress proposal graph")
        runtime = axonmill / "axonmill/runtime"
        implementations = {name: runtime / name for name in ("xpress_refiner.py", "xpress_choices.py")}
        if capture_gate:
            if target.get("entrypoint") != "prediction_target:load" or not spec.get("group_projections"):
                raise ValueError("the captured MLP gate needs the staged packed-projection verifier")
            composition = target["stage_composition"]
            provider = "captured-packed-gate"
            contract = dict(name="mlp.capture-gate", version=1, attributes=dict(dtype="bf16", activation="rounded-silu"))
            composition["stages"]["verify"]["mlp_gate"] = dict(requires=contract, provider=provider)
            composition["providers"][provider] = dict(offers=contract, devices=["cuda"])
            target["stage_entrypoints"][provider] = "packed_ops.captured_mlp_gate:bind"
            implementations["prediction_target.py"] = axonmill / "evidence/dflash/target.py"
            for name in ("projections", "grouped", "mlp_contract", "captured_mlp_gate"):
                implementations[f"packed_ops/{name}.py"] = runtime / f"{name}.py"
        write_release(source, destination, manifest, target, implementations)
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
    parser.add_argument("--capture-gate", action="store_true", help="also bind a verifier with rounded BF16 SiLU")
    args = parser.parse_args()
    stage(args.source, args.destination, args.axonmill, capture_choices=args.capture_choices, capture_gate=args.capture_gate)
