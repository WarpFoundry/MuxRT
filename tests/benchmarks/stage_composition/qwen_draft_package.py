"""Qualify an already packed proposal vocabulary on the staged Qwen MTP release."""

import argparse
import copy
import json
import os
from pathlib import Path
import shutil


def stage(source, donor, destination, widths, whole_prefill=False):
    source_info, donor_info = [json.loads((p / "source.json").read_text()) for p in (source, donor)]
    if not source_info["weights_sha256"] or source_info["weights_sha256"] != donor_info["weights_sha256"]:
        raise ValueError("proposal head and target must originate from the same checkpoint")
    manifest = json.loads((source / "muxrt_model.json").read_text())
    targets = manifest["targets"]["cuda"]
    original, = (t for t in targets if t["profile"] == "mtp-draft-int8")
    if original["speculative_decoding"]["entrypoint"] != "qwen_prefill_worker:bind":
        raise ValueError("expected the layer-prefill MTP qualification package")
    if not widths or min(widths) < 1 or len(set(widths)) != len(widths):
        raise ValueError("draft widths must be distinct positive integers")
    donor_files = json.loads((donor / "muxrt_model.json").read_text())["files"]
    files = ("draft-vocab-int4.safetensors", "int8_decode.py", "libint8_decode.so", "mtp_draft_vocab.py")
    if not set(files).issubset(donor_files):
        raise ValueError("donor release does not publish the required packed projection")
    shutil.copytree(source, destination, copy_function=os.link)
    subdir = destination / "draft_projection"
    subdir.mkdir()
    adapter = Path(__file__).with_name("qwen_draft_worker.py")
    shutil.copyfile(adapter, destination / adapter.name)
    added = [adapter.name]
    for name in files:
        os.link(donor / name, subdir / name)
        added.append("draft_projection/" + name)
    manifest["files"].extend(added)
    provider = "qwen35.int4-vocabulary"
    contract = dict(name="mtp.proposal-vocabulary", version=1,
                    attributes=dict(input="bf16-hidden", output="full-vocabulary-logits",
                                    precision="int4", checkpoint=source_info["hub_revision"]))
    for width in widths:
        target = copy.deepcopy(original)
        target["profile"] = f"mtp-draft-int4-w{width}"
        target["files"].remove("draft-vocab-int8.safetensors")
        target["files"].extend(added)
        decoder = target["speculative_decoding"]
        decoder["entrypoint"] = adapter.stem + ":bind"
        decoder["options"].pop("draft_vocab_precision")
        decoder["options"]["draft_tokens"] = width
        composition = target["stage_composition"]
        if whole_prefill:
            prefill = composition["stages"].pop("prefill")["forward"]["provider"]
            del composition["providers"][prefill]
        composition["stages"]["decode"] = dict(proposal_head=dict(requires=contract, provider=provider))
        composition["providers"][provider] = dict(offers=contract, devices=["cuda"])
        targets.append(target)
    declaration = destination / "muxrt_model.json"
    declaration.unlink()
    declaration.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "donor", "destination"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--width", type=int, nargs="+", default=[2])
    parser.add_argument("--whole-prefill", action="store_true")
    args = parser.parse_args()
    stage(args.source, args.donor, args.destination, args.width, args.whole_prefill)
