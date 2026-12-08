"""Select the two-way Markov rank provider in an existing DSpark qualification release."""

import argparse
import json
from pathlib import Path

from .release_files import write_release


def stage(source, destination, runtime):
    manifest = json.loads((source / "muxrt_model.json").read_bytes())
    target, = (t for t in manifest["targets"]["cuda"]
               if t.get("speculative_decoding", {}).get("entrypoint") == "dspark:bind")
    composition = target["stage_composition"]
    proposals = composition["stages"]["propose"]
    contract = dict(name="dspark.markov-rank", version=1, attributes=dict(
        batch="one", scoring="bf16-token-bias", output="greedy-top-two"))
    provider = "associative-markov"
    entries = target["stage_entrypoints"]
    additions = {"associative_markov.py": runtime / "dspark_markov.py"}
    if provider in composition["providers"] or provider in entries:
        raise ValueError("the ranking provider already exists")
    if "rank" in proposals:
        if proposals["rank"]["requires"] != contract:
            raise ValueError("the existing rank slot requires a different capability")
        proposals["rank"]["provider"] = provider
    else:
        if target.get("entrypoint") != "prediction_target:load":
            raise ValueError("this fixture needs the staged DSpark target to add a rank slot")
        # Keep the source loader available to any other profile in this release.
        additions["rank_target.py"] = Path(__file__).resolve().parents[1] / "dspark/target.py"
        target["entrypoint"] = "rank_target:load"
        proposals["rank"] = dict(requires=contract, provider=provider)
    if additions.keys() & set(manifest["files"]):
        raise ValueError("a ranking fixture filename is already in use")
    composition["providers"][provider] = dict(offers=contract, devices=["cuda"])
    entries[provider] = "associative_markov:build_associative"
    write_release(source, destination, manifest, target, additions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "destination", "runtime"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    stage(args.source, args.destination, args.runtime)
