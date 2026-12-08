"""Stage a real ABI 1 Whisper release with separately bound encoder and decoder stages."""

import argparse
import json
import os
from pathlib import Path
import shutil


def stage(source, destination, encoder="eager", decoder_turn_steps=1, report_once=False,
          encoder_boundary=None, architecture=None, decoder_graph=None, waveform_handoff=False, outside_pool_mib=None,
          decoder_prefix_width=None, compact_waveform=False, feature_handoff=False, deferred_snapshot=False):
    if decoder_prefix_width is not None and (
        decoder_graph is None or type(decoder_prefix_width) is not int or decoder_prefix_width < 1
    ):
        raise ValueError("decoder_prefix_width requires a decoder graph and a positive token count")
    if outside_pool_mib is not None and outside_pool_mib < 0:
        raise ValueError("outside_pool_mib must be nonnegative")
    if deferred_snapshot and (encoder_boundary is None or waveform_handoff or compact_waveform or feature_handoff):
        raise ValueError("the deferred snapshot profile uses the split encoder forward")
    if feature_handoff and (encoder_boundary is None or waveform_handoff or compact_waveform):
        raise ValueError("feature handoff requires its own split encoder provider")
    if compact_waveform and (waveform_handoff or encoder_boundary is None):
        raise ValueError("compact waveform input requires the split encoder provider")
    if waveform_handoff and encoder_boundary is None:
        raise ValueError("a waveform handoff needs a split waveform encoder")
    if decoder_turn_steps < 1:
        raise ValueError("decoder_turn_steps must be positive")
    if report_once and decoder_turn_steps == 1:
        raise ValueError("turn-level reporting needs a multi-step decoder turn")
    if encoder_boundary is not None:
        if encoder != "waveform-graph" or architecture is None:
            raise ValueError("a split waveform graph needs the staged model code")
        cuts = [encoder_boundary] if type(encoder_boundary) is int else encoder_boundary
        if not cuts or any(type(i) is not int or i < 0 for i in cuts) or any(a >= b for a, b in zip(cuts, cuts[1:])):
            raise ValueError("encoder boundaries must be increasing nonnegative offsets")
        encoder_boundary = cuts[0] if len(cuts) == 1 else list(cuts)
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
        # Additional captures have a larger non-pool footprint on the qualified GPU.
        target["outside_pool_mib"] = 384 if isinstance(encoder_boundary, list) or encoder_boundary == 0 else 224
    if outside_pool_mib is not None:
        target["outside_pool_mib"] = outside_pool_mib
    if encoder == "waveform-graph":
        audio["attributes"]["input"] = "waveform"
    encoder = {
        "eager": "whisper.audio",
        "mel-graph": "whisper.audio.graph",
        "waveform-graph": "whisper.waveform.graph" if encoder_boundary is None else "whisper.waveform.split-graph",
    }[encoder]
    if feature_handoff:
        encoder = "whisper.waveform.feature-handoff"
    if compact_waveform:
        encoder = "whisper.waveform.compact-window"
    if waveform_handoff:
        encoder = "whisper.waveform.ready-handoff"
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
    if encoder_boundary is not None:
        symbol = "bind_waveform_handoff" if waveform_handoff else "bind"
        if feature_handoff:
            symbol = "bind_feature_handoff"
        if compact_waveform:
            symbol = "bind_compact_waveform"
        target.setdefault("stage_entrypoints", {})[encoder] = f"worker.whisper_encoder_turns:{symbol}"
    if deferred_snapshot:
        provider = "muxrt.deferred-snapshot"
        contract = dict(name="muxrt.stage-buffer-snapshot", version=1)
        composition = target["stage_composition"]
        composition["stages"]["encode"]["snapshot"] = dict(requires=contract, provider=provider)
        forward = dict(audio, attributes=dict(audio["attributes"], snapshot="before-write"))
        composition["stages"]["encode"]["forward"]["requires"] = forward
        composition["providers"][encoder]["offers"] = forward
        composition["providers"][provider] = dict(offers=contract, devices=["cuda"],
                                                  requires_slots={"encode": {"forward": forward}})
        target["stage_entrypoints"][provider] = dict(
            source="installed", entrypoint="plugins.common.memory.deferred_snapshot:DeferredSnapshot")

    if decoder_graph is not None:
        if architecture is None or target["worker_options"].get("weight_stream_mib"):
            raise ValueError("the token graph needs a resident model with a decoder sequence interface")
        module = "worker/whisper_decode_graph.py"
        shutil.copyfile(decoder_graph, destination / module)
        attention = decoder_graph.with_name("whisper_single_query.py")
        shutil.copyfile(attention, destination / "worker" / attention.name)
        manifest["files"].extend([module, "worker/" + attention.name])
        provider = "whisper.decoder.session-graph" if decoder_prefix_width is None else "whisper.decoder.prefix-session-graph"
        warmup = {} if decoder_prefix_width is None else {"prefix_width": decoder_prefix_width}
        contract = dict(name="whisper.greedy-sequence", version=1,
                        attributes=dict(state="exclusive-or-private", selection="suppressed-argmax"))
        composition = target["stage_composition"]
        composition["stages"]["decode"]["tokens"] = dict(requires=contract, provider=provider)
        composition["providers"][provider] = dict(offers=contract, devices=["cuda"], warmup=warmup)
        target.setdefault("stage_entrypoints", {})[provider] = "worker.whisper_decode_graph:bind"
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
    parser.add_argument("--encoder-boundary", type=int, action="append",
                        help="capture a handoff after this many encoder layers; repeat in order for additional cuts")
    parser.add_argument("--outside-pool-mib", type=int, help="measured space outside the private CUDA pool within the fixed grant")
    parser.add_argument("--architecture", type=Path)
    parser.add_argument("--decoder-graph", type=Path, help="bind an external resident token-sequence provider")
    parser.add_argument("--decoder-prefix-width", type=int, help="capture initialization for this number of prompt tokens")
    parser.add_argument("--waveform-handoff", action="store_true", help="yield prepared waveform storage before encoder dispatch on demand")
    parser.add_argument("--compact-waveform", action="store_true", help="transfer valid samples into the fixed encoder window")
    parser.add_argument("--feature-handoff", action="store_true", help="offer a handoff after log-mel extraction")
    parser.add_argument("--deferred-snapshot", action="store_true", help="preserve interrupted buffers on first overwrite")
    args = parser.parse_args()
    stage(args.source, args.destination, args.encoder, args.decoder_turn_steps, args.report_once,
          args.encoder_boundary, args.architecture, args.decoder_graph, args.waveform_handoff, args.outside_pool_mib,
          args.decoder_prefix_width, args.compact_waveform, args.feature_handoff, args.deferred_snapshot)
