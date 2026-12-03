"""Stage a real ABI 1 Whisper release with separately bound encoder and decoder stages."""

import argparse
import json
import os
from pathlib import Path
import shutil


def stage(source, destination, encoder="eager"):
    shutil.copytree(source, destination, copy_function=os.link)
    declaration = destination / "muxrt_model.json"
    manifest = json.loads(declaration.read_text())
    target = manifest["targets"]["cuda"]
    assert target["python_worker"] == "worker/worker.py"
    adapter = Path(__file__).with_name("whisper_stage_worker.py")
    name = "worker/" + adapter.name
    shutil.copyfile(adapter, destination / name)
    manifest["files"].append(name)
    target["python_worker"] = name
    audio = dict(
        name="whisper.audio", version=1, attributes=dict(input="mel", output="cross-kv")
    )
    greedy = dict(
        name="token-selection",
        version=1,
        attributes=dict(semantics="greedy-with-suppression"),
    )
    if encoder == "waveform-graph":
        audio["attributes"]["input"] = "waveform"
    encoder = {
        "eager": "whisper.audio",
        "mel-graph": "whisper.audio.graph",
        "waveform-graph": "whisper.waveform.graph",
    }[encoder]
    if encoder != "whisper.audio":
        target["worker_options"].pop("weight_stream_mib", None)
    target["stage_composition"] = dict(
        stages=dict(
            encode=dict(forward=dict(requires=audio, provider=encoder)),
            decode=dict(
                selection=dict(requires=greedy, provider="whisper.greedy.cuda")
            ),
        ),
        providers={
            encoder: dict(offers=audio, devices=["cuda"]),
            "whisper.greedy.cuda": dict(offers=greedy, devices=["cuda"]),
        },
    )
    # This is the only hard-linked file whose contents change.
    declaration.unlink()
    declaration.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--encoder", choices=["eager", "mel-graph", "waveform-graph"], default="eager"
    )
    args = parser.parse_args()
    stage(args.source, args.destination, args.encoder)
