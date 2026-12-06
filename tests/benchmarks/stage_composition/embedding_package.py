"""Prepare a graph-enabled copy of the reference embedding package for service tests."""

import argparse
import json
import os
from pathlib import Path
import shutil


def stage(source, destination, architecture, shape, *, cls_min_positions=None, row_shape=None,
          ids_only=False, yield_after_prepare=False, shared_tokenizer=False, graph_io=None, extra_shapes=(), shape_policy="smallest", handoff_point=None):
    if cls_min_positions is not None and cls_min_positions < 1:
        raise ValueError("CLS projection threshold must be positive")
    if row_shape is not None and cls_min_positions is None:
        raise ValueError("row turns require a CLS position threshold")
    if (ids_only or yield_after_prepare or handoff_point) and row_shape is None:
        raise ValueError("row input and handoff providers require a row shape")
    shutil.copytree(source, destination, copy_function=os.link)
    manifest = destination / "muxrt_model.json"
    package = json.loads(manifest.read_text())
    target = package["targets"]["cuda"]
    options = target["worker_options"]
    assert target["python_worker"] == "worker/worker.py"
    assert options["architecture_module"] == "@release/worker/bge.py"
    options.pop("weight_stream_mib", None)
    options["graph_shape"] = shape
    if extra_shapes:
        options["extra_graph_shapes"] = extra_shapes
    model = destination / "worker/bge.py"
    model.unlink()
    shutil.copyfile(architecture, model)
    for name in ("embedding_stage_worker.py", "embedding_graph.py", "embedding_shape_graphs.py"):
        entry = "worker/" + name
        shutil.copyfile(Path(__file__).with_name(name), destination / entry)
        package["files"].append(entry)
    target["python_worker"] = "worker/embedding_stage_worker.py"
    contract = dict(
        name="embedding.forward", version=1, attributes={"output": "normalized-cls"}
    )
    provider = "embedding.cuda.graph"
    if cls_min_positions is not None:
        options["cls_min_positions"] = cls_min_positions
        provider = "embedding.cuda.cls-graph"
    target["stage_composition"] = dict(
        stages={"encode": {"forward": dict(requires=contract, provider=provider)}},
        providers={provider: dict(offers=contract, devices=["cuda"])},
    )
    if extra_shapes:
        stages = target["stage_composition"]
        contract = dict(name="embedding.graph-dispatch", version=1,
                        attributes=dict(input="bert-ids-types-mask", output="normalized-cls"))
        symbol = {"smallest": "bind", "exact": "bind_exact"}[shape_policy]
        name = "embedding.cuda.shapes-" + shape_policy
        stages["stages"]["encode"]["shapes"] = dict(requires=contract, provider=name)
        forward = stages["stages"]["encode"]["forward"]["requires"]
        stages["providers"][name] = dict(offers=contract, devices=["cuda"],
                                        requires_slots={"encode": {"forward": forward}})
        target.setdefault("stage_entrypoints", {})[name] = "worker.embedding_shape_graphs:" + symbol
    if row_shape is not None:
        entry = "worker/embedding_row_turn.py"
        shutil.copyfile(Path(__file__).with_name("embedding_row_turn.py"), destination / entry)
        package["files"].append(entry)
        options["row_shape"] = row_shape
        turn = dict(name="embedding.turn", version=1, attributes={"unit": "texts"})
        stages = target["stage_composition"]
        turn_provider = "embedding.cuda.prepared-row-turn" if yield_after_prepare else "embedding.cuda.row-turn"
        if handoff_point:
            turn_provider, factory = {
                "prepared": ("embedding.cuda.prepared-input-turn", "worker.embedding_row_turn:bind_prepared_inputs"),
                "host-result": ("embedding.cuda.host-delivery-turn", "worker.embedding_output_turn:bind"),
            }[handoff_point]
            target.setdefault("stage_entrypoints", {})[turn_provider] = factory
        stages["stages"]["encode"]["turn"] = dict(requires=turn, provider=turn_provider)
        stages["providers"][turn_provider] = dict(offers=turn, devices=["cuda"])
        if handoff_point:
            forward = stages["stages"]["encode"]["forward"]["requires"]
            stages["providers"][turn_provider]["requires_slots"] = {"encode": {"forward": forward}}
    if ids_only or shared_tokenizer:
        entry = "worker/embedding_row_inputs.py"
        shutil.copyfile(Path(__file__).with_name("embedding_row_inputs.py"), destination / entry)
        package["files"].append(entry)
        stages = target["stage_composition"]
        name = "embedding.tokenizer.all-inputs" if shared_tokenizer else "embedding.tokenizer.ids-only"
        inputs = dict(name="embedding.row-inputs", version=1,
                      attributes=dict(layout="bert-ids-types-mask", padding="longest", device="host"))
        stages["stages"]["prepare"] = {"tokenize": dict(requires=inputs, provider=name)}
        stages["providers"][name] = dict(offers=inputs, devices=["cuda"])
        if shared_tokenizer:
            target.setdefault("stage_entrypoints", {})[name] = "worker.embedding_row_inputs:bind"
        else:
            stages["providers"][name]["requires_slots"] = {"encode": {"turn": turn}}
    if handoff_point == "host-result":
        entry = "worker/embedding_output_turn.py"
        shutil.copyfile(Path(__file__).with_name("embedding_output_turn.py"), destination / entry)
        package["files"].append(entry)
    if graph_io:
        stages = target["stage_composition"]
        capture = dict(name="embedding.graph-capture", version=1,
                       attributes=dict(result="normalized-cls", consumption="synchronous-host"))
        name, symbol = {
            "host-result": ("embedding.cuda.pinned-result", "capture_host_result"),
            "round-trip": ("embedding.cuda.pinned-io", "capture_round_trip"),
        }[graph_io]
        stages["stages"]["encode"]["capture"] = dict(requires=capture, provider=name)
        stages["providers"][name] = dict(offers=capture, devices=["cuda"])
        target.setdefault("stage_entrypoints", {})[name] = f"worker.embedding_graph:{symbol}"
    manifest.unlink()
    manifest.write_text(json.dumps(package, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "destination", "architecture"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--shape", type=int, nargs=2, required=True, metavar=("TEXTS", "TOKENS")
    )
    parser.add_argument("--extra-shape", nargs=2, type=int, action="append", default=[], metavar=("ROWS", "TOKENS"),
                        help="capture another input envelope at worker activation")
    parser.add_argument("--shape-policy", choices=("smallest", "exact"), default="smallest",
                        help="select a release provider for the extra capture shapes")
    parser.add_argument("--cls-min-positions", type=int, help="minimum padded batch positions for the CLS-only final layer")
    parser.add_argument("--row-shape", nargs=2, type=int, metavar=("ROWS", "TOKENS"))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--shared-tokenizer", action="store_true", help="bind one tokenizer for steps, row turns and batches")
    selection.add_argument("--ids-only", action="store_true", help="bind the host tokenizer for row inputs")
    handoff = parser.add_mutually_exclusive_group()
    handoff.add_argument("--handoff-all-shapes", dest="handoff_point", action="store_const", const="prepared", help="offer a handoff after tokenization for any input shape")
    handoff.add_argument("--handoff-before-output", dest="handoff_point", action="store_const", const="host-result",
                         help="also offer a handoff while the session owns its completed host result")
    handoff.add_argument("--yield-after-prepare", action="store_true", help="offer a handoff before the row graph")
    parser.add_argument("--graph-io", choices=("host-result", "round-trip"),
                        help="select CUDA graph transfers with runner-owned pinned buffers")
    args = parser.parse_args()
    stage(args.source, args.destination, args.architecture, args.shape, cls_min_positions=args.cls_min_positions, row_shape=args.row_shape,
          ids_only=args.ids_only, yield_after_prepare=args.yield_after_prepare, shared_tokenizer=args.shared_tokenizer,
          graph_io=args.graph_io, extra_shapes=args.extra_shape, shape_policy=args.shape_policy, handoff_point=args.handoff_point)
