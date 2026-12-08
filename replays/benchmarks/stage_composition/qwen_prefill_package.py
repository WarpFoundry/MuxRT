"""Stage the frozen MTP package with an optional prefill provider for qualification."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil


def stage(source, destination, group, decode_rounds=None, decode_slice_ms=None, *, yield_after_setup=False):
    # The archived decoder and its first-token response schema form the control.
    digest = hashlib.sha256((source / "qwen35_mtp.py").read_bytes()).hexdigest()
    if digest != "838ec551a80b37c52dbf905be49215b1a6875cdce4958abc33ec3c0bf6cab99d":
        raise ValueError("this qualification package requires the frozen Qwen3.5 MTP decoder")
    manifest = json.loads((source / "muxrt_model.json").read_text())
    target, = (t for t in manifest["targets"]["cuda"] if t["profile"] == "mtp-draft-int8")
    decoder = target["speculative_decoding"]
    assert decoder["entrypoint"] == "qwen35_mtp:bind"
    shutil.copytree(source, destination, copy_function=os.link)
    module = Path(__file__).with_name("qwen_prefill_worker.py")
    shutil.copyfile(module, destination / module.name)
    manifest["files"].append(module.name)
    target["files"].append(module.name)
    decoder["entrypoint"] = module.stem + ":bind"
    decoder["options"]["layers_per_check"] = group
    if decode_rounds is not None:
        decoder["options"]["rounds_per_step"] = decode_rounds
    if decode_slice_ms is not None:
        decoder["options"]["slice_ms"] = decode_slice_ms
    contract = dict(name="qwen35.hybrid-text-prefill", version=1,
                    attributes=dict(output="all-hidden-and-hybrid-cache"))
    provider = "qwen35.setup-turn" if yield_after_setup else "qwen35.layer-turn"
    target["stage_composition"] = dict(
        stages=dict(prefill=dict(forward=dict(requires=contract, provider=provider))),
        providers={provider: dict(offers=contract, devices=["cuda"])},
    )
    declaration = destination / "muxrt_model.json"
    declaration.unlink()
    declaration.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--layers-per-check", type=int, default=4)
    parser.add_argument("--decode-rounds", type=int)
    parser.add_argument("--decode-slice-ms", type=float)
    parser.add_argument("--yield-after-setup", action="store_true")
    args = parser.parse_args()
    stage(args.source, args.destination, args.layers_per_check, args.decode_rounds, args.decode_slice_ms,
          yield_after_setup=args.yield_after_setup)
