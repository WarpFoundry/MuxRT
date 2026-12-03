"""Prepare a graph-enabled copy of the reference embedding package for service tests."""

import argparse
import json
import os
from pathlib import Path
import shutil


def stage(source, destination, architecture, shape):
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
    target["stage_composition"] = dict(
        stages={"encode": {"forward": dict(requires=contract, provider=provider)}},
        providers={provider: dict(offers=contract, devices=["cuda"])},
    )
    manifest.unlink()
    manifest.write_text(json.dumps(package, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "destination", "architecture"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--shape", type=int, nargs=2, required=True, metavar=("TEXTS", "TOKENS")
    )
    args = parser.parse_args()
    stage(args.source, args.destination, args.architecture, args.shape)
