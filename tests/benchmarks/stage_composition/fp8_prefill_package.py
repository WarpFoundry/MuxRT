"""Add package-owned FP8 prefill readiness to a staged DSpark target release."""

import argparse
import json
import os
from pathlib import Path
import shutil


def stage(source, destination, runtime, *, wide_selector=False):
    filename = "muxrt_model.json"
    manifest = json.loads((source / filename).read_bytes())
    target, = (p for p in manifest["targets"]["cuda"] if p.get("speculative_decoding"))
    if (target["speculative_decoding"]["entrypoint"] != "dspark:bind"
            or target.get("entrypoint") != "prediction_target:load"
            or "fp8_kernel_revision.txt" not in manifest["files"]):
        raise ValueError("expected a stage-bound verifier with a pinned FP8 projection kernel")
    comp = target["stage_composition"]
    key = "fp8-prefill-tiles"
    name = "fp8_prefill_readiness.py"
    slots = comp["stages"].setdefault("prefill", {})
    if "prepare" in slots or key in comp["providers"] or name in manifest["files"]:
        raise ValueError("prefill readiness is already provided")
    contract = dict(name="prefill.operator-readiness", version=1,
                    attributes=dict(format="block-scaled-fp8", phase="before-ready"))
    slots["prepare"] = dict(requires=contract, provider=key)
    comp["providers"][key] = dict(offers=contract, devices=["cuda"], warmup={})
    target["stage_entrypoints"][key] = "fp8_prefill_readiness:install"
    if wide_selector:
        selector = "markov_selector.py"
        if selector not in target.get("files", manifest["files"]) or "rank" in comp["stages"]["propose"]:
            raise ValueError("expected a packaged Markov selector with an available ranking slot")
        ranking = dict(name="dspark.markov-rank", version=1, attributes=dict(
            batch="one", scoring="bf16-token-bias", output="greedy-top-two"))
        comp["stages"]["propose"]["rank"] = dict(requires=ranking, provider="wide-markov")
        comp["providers"]["wide-markov"] = dict(offers=ranking, devices=["cuda"])
        target["stage_entrypoints"]["wide-markov"] = "markov_selector:build_wide"
    destination.mkdir()
    for f in manifest["files"]:
        out = destination / f
        out.parent.mkdir(parents=True, exist_ok=True)
        if f == "prediction_target.py":
            shutil.copyfile(Path(__file__).resolve().parents[1] / "dspark/target.py", out)
        elif wide_selector and f == "markov_selector.py":
            shutil.copyfile(runtime / "dspark_markov.py", out)
        else:
            os.link(source / f, out)
    shutil.copyfile(runtime / name, destination / name)
    for row in (manifest, target):
        if "files" in row:
            row["files"].append(name)
    (destination / filename).write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "destination", "runtime"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--wide-selector", action="store_true", help="select the 128-row Markov ranking provider")
    args = parser.parse_args()
    stage(args.source, args.destination, args.runtime, wide_selector=args.wide_selector)
