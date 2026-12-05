"""Stage a real ABI 1 Whisper release with separately bound encoder and decoder stages."""

import argparse
import json
import os
from pathlib import Path
import shutil


def stage(source, destination, encoder="eager", decoder_turn_steps=1, report_once=False,
          encoder_boundary=None, architecture=None):
    if decoder_turn_steps < 1:
        raise ValueError("decoder_turn_steps must be positive")
    if report_once and decoder_turn_steps == 1:
        raise ValueError("turn-level reporting needs a multi-step decoder turn")
    if encoder_boundary is not None and (encoder != "waveform-graph" or encoder_boundary < 1 or architecture is None):
        raise ValueError("a split waveform graph needs a positive layer boundary and the staged model code")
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
    if architecture is not None:
        model = destination / "worker/whisper.py"
        model.unlink()
        shutil.copyfile(architecture, model)
    if encoder_boundary is not None:
        extension = "worker/whisper_encoder_turns.py"
        shutil.copyfile(Path(__file__).with_name("whisper_encoder_turns.py"), destination / extension)
        manifest["files"].append(extension)
        target["worker_options"]["encoder_layer_boundary"] = encoder_boundary
        target["outside_pool_mib"] = 224
    if encoder == "waveform-graph":
        audio["attributes"]["input"] = "waveform"
    encoder = {
        "eager": "whisper.audio",
        "mel-graph": "whisper.audio.graph",
        "waveform-graph": "whisper.waveform.graph" if encoder_boundary is None else "whisper.waveform.split-graph",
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
    if decoder_turn_steps > 1:
        provider = "whisper.decoder.turn-report" if report_once else "whisper.decoder.bounded-turn"
        contract = dict(name="whisper.decoder.turn", version=1)
        composition = target["stage_composition"]
        composition["stages"]["decode"]["turn"] = dict(requires=contract, provider=provider)
        composition["providers"][provider] = dict(offers=contract, devices=["cuda"])
        target["worker_options"]["decoder_turn_steps"] = decoder_turn_steps
        turns = "worker/whisper_decoder_turns.py"
        shutil.copyfile(Path(__file__).with_name("whisper_decoder_turns.py"), destination / turns)
        manifest["files"].append(turns)
        symbol = "report_turn" if report_once else "decoder_turns"
        target["stage_entrypoints"] = {provider: f"worker.whisper_decoder_turns:{symbol}"}
    # Replace the hard link before writing the package-specific manifest.
    declaration.unlink()
    declaration.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--encoder", choices=["eager", "mel-graph", "waveform-graph"], default="eager"
    )
    parser.add_argument("--decoder-turn-steps", type=int, default=1)
    parser.add_argument("--report-once", action="store_true")
    parser.add_argument("--encoder-boundary", type=int)
    parser.add_argument("--architecture", type=Path)
    args = parser.parse_args()
    stage(args.source, args.destination, args.encoder, args.decoder_turn_steps, args.report_once,
          args.encoder_boundary, args.architecture)
