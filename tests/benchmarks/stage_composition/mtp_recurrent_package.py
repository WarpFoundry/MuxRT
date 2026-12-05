"""Build a stage-bound variant of a grouped-query, static-gain MTP release."""

import argparse
import json
import os
from pathlib import Path
import shutil


def stage(source, destination, runtime, layers_per_check=None, *, graph_prediction=False, paired_gates=False):
    manifest = json.loads((source / "muxrt_model.json").read_bytes())
    config = json.loads((source / "checkpoint/config.json").read_bytes())
    text_config = config.get("text_config", config)
    target = manifest["targets"]["cuda"]
    decoder = target["speculative_decoding"]
    options = decoder["options"]
    if (text_config.get("model_type") != "qwen3_5_text"
            or text_config.get("dtype", text_config.get("torch_dtype")) != "bfloat16"
            or config.get("quantization_config") or text_config.get("quantization_config")
            or options.get("gdn_strategy") not in ("snapshots", "snapshots_direct_history")
            or options.get("norm") not in (None, "static_gain")):
        raise ValueError("expected a Qwen3.5 MTP snapshot verifier with a static-gain source profile")
    files = set(manifest["files"])
    replacements = {"qwen35_mtp.py", "speculative_gdn.py"}
    if not replacements.union({"static_gain.py", "masked_query_groups.py"}) <= files:
        raise ValueError("the source is missing the qualified MTP modules")
    contract = dict(name="mtp.recurrent-decay", version=1,
                    attributes=dict(parameter="fp32-negative-exp", layout="gdn-snapshots"))
    if "stage_composition" in target:
        if not paired_gates or graph_prediction or layers_per_check is not None:
            raise ValueError("an existing recurrent release can replace just its snapshot gate provider")
        composition = target["stage_composition"]
        slot = composition["stages"].get("verify", {}).get("recurrent", {})
        old = slot.get("provider")
        entries = target["stage_entrypoints"]
        if (slot.get("requires") != contract or entries.get(old) != "speculative_gdn:prepare_decay"
                or not options.get("graph_capacity")):
            raise ValueError("expected a captured verifier bound to prepared snapshot decay")
        key = "paired-snapshot-gates"
        if key in composition["providers"]:
            raise ValueError("the paired gate provider is already declared")
        slot["provider"] = key
        composition["providers"][key] = composition["providers"][old]
        entries[key] = "speculative_gdn:prepare_snapshot_gates"
        if not any(peer.get("provider") == old for slots in composition["stages"].values()
                   for peer in slots.values()):
            del composition["providers"][old], entries[old]
        write_release(source, destination, runtime, manifest, target, {"speculative_gdn.py", "gdn_gates.py"})
        return
    if decoder["entrypoint"] != "qwen35_mtp:bind":
        raise ValueError("expected the source MTP decoder entrypoint")
    key = "paired-snapshot-gates" if paired_gates else "prepared-decay"
    if paired_gates:
        if not options.get("graph_capacity"):
            raise ValueError("paired snapshot gates require a captured verifier")
        replacements.add("gdn_gates.py")
    target["stage_composition"] = dict(
        stages={"verify": {"recurrent": dict(requires=contract, provider=key)}},
        providers={key: dict(offers=contract, devices=["cuda"])},
    )
    entry = "prepare_snapshot_gates" if paired_gates else "prepare_decay"
    target["stage_entrypoints"] = {key: f"speculative_gdn:{entry}"}
    decoder["entrypoint"] = "qwen35_mtp:bind_recurrent_stage"
    options.update(grouped_query_rows=True, norm="static_gain")
    if layers_per_check is not None:
        if type(layers_per_check) is not int or layers_per_check < 1:
            raise ValueError("layers_per_check must be positive")
        key = "qwen35.layer-turn"
        contract = dict(name="qwen35.hybrid-text-prefill", version=1,
                        attributes=dict(output="all-hidden-and-hybrid-cache"))
        composition = target["stage_composition"]
        composition["stages"]["prefill"] = {"forward": dict(requires=contract, provider=key)}
        composition["providers"][key] = dict(offers=contract, devices=["cuda"])
        target["stage_entrypoints"][key] = "layer_prefill:bind"
        decoder["entrypoint"] = "qwen35_mtp:bind_staged"
        options["layers_per_check"] = layers_per_check
        replacements.add("layer_prefill.py")
    if graph_prediction:
        from tests.benchmarks.stage_composition.graph_head_package import declare_prediction

        if not options.get("graph_capacity") or "speculative_graph.py" not in files:
            raise ValueError("graph prediction needs a captured target verifier")
        module = Path("greedy_graph_head.py")
        declare_prediction(target, module)
        replacements.update((str(module), "speculative_graph.py"))
    write_release(source, destination, runtime, manifest, target, replacements)


def write_release(source, destination, runtime, manifest, target, replacements):
    for declaration in (manifest, target):
        if "files" in declaration:
            declaration["files"].extend(sorted(replacements.difference(declaration["files"])))
    destination.mkdir()
    for name in manifest["files"]:
        out = destination / name
        out.parent.mkdir(parents=True, exist_ok=True)
        if name in replacements:
            shutil.copyfile(runtime / name, out)
        else:
            os.link(source / name, out)
    (destination / "muxrt_model.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "destination", "runtime"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layers-per-check", type=int, help="also bind a resumable prefill provider")
    parser.add_argument("--graph-prediction", action="store_true", help="bind the dense BF16 greedy graph head")
    parser.add_argument("--paired-gates", action="store_true", help="bind paired recurrent gates for snapshot verification")
    args = parser.parse_args()
    stage(args.source, args.destination, args.runtime, args.layers_per_check,
          graph_prediction=args.graph_prediction, paired_gates=args.paired_gates)
