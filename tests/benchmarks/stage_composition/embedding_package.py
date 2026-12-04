"""Prepare a graph-enabled copy of the reference embedding package for service tests."""

import argparse
import json
import os
from pathlib import Path
import shutil


def stage(source, destination, architecture, shape, *, cls_min_positions=None, row_shape=None):
    if cls_min_positions is not None and cls_min_positions < 1:
        raise ValueError("CLS projection threshold must be positive")
    if row_shape is not None and cls_min_positions is None:
        raise ValueError("row turns require a CLS position threshold")
    shutil.copytree(source, destination, copy_function=os.link)
    manifest = destination / "muxrt_model.json"
    package = json.loads(manifest.read_text())
    target = package["targets"]["cuda"]
    options = target["worker_options"]
    assert target["python_worker"] == "worker/worker.py"
    assert options["architecture_module"] == "@release/worker/bge.py"
    options.pop("weight_stream_mib", None)
    options["graph_shape"] = shape
    model = destination / "worker/bge.py"
    model.unlink()
    shutil.copyfile(architecture, model)
    entry = "worker/embedding_stage_worker.py"
    shutil.copyfile(
        Path(__file__).with_name("embedding_stage_worker.py"), destination / entry
    )
    package["files"].append(entry)
    target["python_worker"] = entry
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
    if row_shape is not None:
        entry = "worker/embedding_row_turn.py"
        shutil.copyfile(Path(__file__).with_name("embedding_row_turn.py"), destination / entry)
        package["files"].append(entry)
        options["row_shape"] = row_shape
        turn = dict(name="embedding.turn", version=1, attributes={"unit": "texts"})
        stages = target["stage_composition"]
        stages["stages"]["encode"]["turn"] = dict(requires=turn, provider="embedding.cuda.row-turn")
        stages["providers"]["embedding.cuda.row-turn"] = dict(offers=turn, devices=["cuda"])
    manifest.unlink()
    manifest.write_text(json.dumps(package, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "destination", "architecture"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--shape", type=int, nargs=2, required=True, metavar=("TEXTS", "TOKENS")
    )
    parser.add_argument("--cls-min-positions", type=int, help="minimum padded batch positions for the CLS-only final layer")
    parser.add_argument("--row-shape", nargs=2, type=int, metavar=("ROWS", "TOKENS"))
    args = parser.parse_args()
    stage(args.source, args.destination, args.architecture, args.shape, cls_min_positions=args.cls_min_positions, row_shape=args.row_shape)
