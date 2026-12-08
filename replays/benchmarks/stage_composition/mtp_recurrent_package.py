"""Build a stage-bound variant of a grouped-query, static-gain MTP release."""

import argparse
import json
from pathlib import Path
from replays.benchmarks.stage_composition.release_files import write_release


def stage_interactive_prefill(source, destination, runtime):
    """Replace the qualified prefill provider in an existing mixed-workload release."""
    manifest = json.loads((source / "muxrt_model.json").read_bytes())
    target = manifest["targets"]["cuda"]
    composition = target["stage_composition"]
    slot = composition["stages"]["prefill"]["forward"]
    old = slot["provider"]
    new = "qwen35.urgent-layer-turn"
    entries = target["stage_entrypoints"]
    users = [s for slots in composition["stages"].values() for s in slots.values() if s.get("provider") == old]
    if (entries.get(old) != "layer_prefill:bind" or len(users) != 1
            or new in composition["providers"] or old in target.get("plugin_warmups", {})):
        raise ValueError("expected an independent layer-prefill provider")
    composition["providers"][new] = composition["providers"].pop(old)
    del entries[old]
    entries[new] = "layer_prefill:bind_responsive"
    slot["provider"] = new
    write_release(source, destination, manifest, target, {"layer_prefill.py": runtime / "layer_prefill.py"})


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
        write_release(source, destination, manifest, target,
                      {name: runtime / name for name in ("speculative_gdn.py", "gdn_gates.py")})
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
        from replays.benchmarks.stage_composition.graph_head_package import declare_prediction

        if not options.get("graph_capacity") or "speculative_graph.py" not in files:
            raise ValueError("graph prediction needs a captured target verifier")
        module = Path("greedy_graph_head.py")
        declare_prediction(target, module)
        replacements.update((str(module), "speculative_graph.py"))
    write_release(source, destination, manifest, target, {name: runtime / name for name in replacements})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "destination", "runtime"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layers-per-check", type=int, help="also bind a resumable prefill provider")
    parser.add_argument("--graph-prediction", action="store_true", help="bind the dense BF16 greedy graph head")
    parser.add_argument("--paired-gates", action="store_true", help="bind paired recurrent gates for snapshot verification")
    parser.add_argument("--interactive-prefill", action="store_true", help="replace only the existing prefill provider")
    args = parser.parse_args()
    if args.interactive_prefill:
        if args.layers_per_check is not None or args.graph_prediction or args.paired_gates:
            parser.error("--interactive-prefill operates on a previously staged release")
        stage_interactive_prefill(args.source, args.destination, args.runtime)
        raise SystemExit(0)
    stage(args.source, args.destination, args.runtime, args.layers_per_check,
          graph_prediction=args.graph_prediction, paired_gates=args.paired_gates)
