"""Verify suspended Whisper encodings across reuse of one instance's captured buffers."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import wave


def exact_elements(actual, expected):
    import torch
    count = 0
    for tensors, reference in zip(actual, expected, strict=True):
        for item, ref in zip(tensors, reference, strict=True):
            assert torch.equal(item, ref)
            count += item.numel()
    return count


def time_handoffs(model, wave, pcm_bytes, reference, hint, torch, repeats):
    rows = []
    for _ in range(repeats):
        hint.write_bytes(b"\1")
        turns = model.encode_turns(wave, pcm_bytes)
        torch.cuda.synchronize()
        start = perf_counter_ns()
        boundary = next(turns)
        torch.cuda.synchronize()
        paused = perf_counter_ns()
        hint.write_bytes(b"\0")
        resume = perf_counter_ns()
        try:
            next(turns)
        except StopIteration as done:
            result = done.value
        else:
            raise AssertionError("encoder did not finish after the hint cleared")
        torch.cuda.synchronize()
        finish = perf_counter_ns()
        assert boundary["phase"] == "asr_encoder_input"
        rows.append(dict(to_boundary_us=(paused - start) / 1000, resume_us=(finish - resume) / 1000,
                         exact_elements=exact_elements(result, reference)))
    return rows


def audit(package, wav, waveform_handoff=False, detached=False, timed_repeats=0):
    meta = json.loads((package / "muxrt_model.json").read_text())
    options = meta["targets"]["cuda"]["worker_options"]
    sys.path.insert(0, str(package / "worker"))
    _REPO = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
    from worker import load
    from whisper_stage_worker import waveform_frontend
    from runtime.release_modules import ReleaseModules
    import numpy as np
    import torch
    from runtime import cooperation

    device = "cuda:" + os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    plan = dict(tasks=meta["tasks"], compute=[device], resident_mib={device: meta["targets"]["cuda"]["resident_mib"]["$device"]},
                options={k: str(package / v.removeprefix("@release/")) if isinstance(v, str) and v.startswith("@release/") else v
                         for k, v in options.items()})
    with TemporaryDirectory() as tmp, torch.inference_mode():
        hint = Path(tmp) / "yield"
        hint.write_bytes(b"\0")
        if detached:
            os.environ.pop("MUXRT_WORKER_YIELD_PAGE", None)
        else:
            os.environ["MUXRT_WORKER_YIELD_PAGE"] = str(hint)
        cooperation.attach()
        backend = load(plan)
        model = backend.model
        eager = model.encode
        prepare, mel = waveform_frontend(model.features, torch)
        with wave.open(str(wav)) as src:
            pcm = np.frombuffer(src.readframes(src.getnframes()), dtype="<i2").astype("float32") / 32768
        capacity = model.features.n_samples
        signals = [pcm, pcm[::-1], pcm[:16000], np.zeros(32000, dtype=np.float32)]
        waves = [prepare(s, 16000, "pt").input_features.cuda() for s in signals]
        expected = [eager(mel(s)) for s in waves]
        target = meta["targets"]["cuda"]
        provider = target["stage_composition"]["stages"]["encode"]["forward"]["provider"]
        exports = ReleaseModules(package).stage_providers(
            {"encode": {slot: spec["provider"] for slot, spec in target["stage_composition"]["stages"]["encode"].items()}},
            target.get("stage_entrypoints", {}))
        if "encode" in exports:
            bind = exports["encode"]["forward"]
        else:
            from whisper_encoder_turns import bind
        snapshot = exports.get("encode", {}).get("snapshot")
        copies = []
        def counted_slot(buffer, *, reserve, copy):
            def counted_copy(destination, source):
                copies.append(buffer.numel() * buffer.element_size())
                copy(destination, source)
            return snapshot(buffer, reserve=reserve, copy=counted_copy)
        settings = {}
        if snapshot is not None:
            settings["snapshot_factory"] = snapshot if timed_repeats else counted_slot
        bind(backend, options["encoder_layer_boundary"], prepare, mel, **settings)
        def transfer(signal):
            value = model.features(signal, 16000, "pt").input_features
            return model.transfers.move(value, "cuda", "audio_features")

        compact = provider == "whisper.waveform.compact-window"
        before = model.transfers.bytes_by_role["audio_features"]
        waves = [transfer(signal) for signal in signals]
        sizes = [w.numel() * w.element_size() for w in waves]
        assert sizes == [4 * (len(signal) if compact else capacity) for signal in signals]
        assert model.transfers.bytes_by_role["audio_features"] - before == sum(sizes)
        model.encode(waves[0])
        # Reuse a window containing nonzero samples at its final position, then
        # shrink to one sample. A stale tail changes the entire mel spectrogram.
        edge_cases = []
        for signal in (np.resize(pcm, capacity), pcm[:1]):
            reference = eager(mel(prepare(signal, 16000, "pt").input_features.cuda()))
            count = exact_elements(model.encode(transfer(signal)), reference)
            edge_cases.append(dict(samples=len(signal), elements=count))
        if timed_repeats:
            return dict(samples=time_handoffs(model, waves[0], len(pcm) * 2, expected[0], hint, torch, timed_repeats))
        snapshot_check = {}
        if snapshot is not None and not detached:
            copies.clear()
            solo = time_handoffs(model, waves[0], len(pcm) * 2, expected[0], hint, torch, 1)
            assert not copies
            snapshot_check = dict(solo_snapshot_copy_bytes=sum(copies), solo_exact_elements=solo[0]["exact_elements"])
        states = [model.encode_turns(s, len(raw) * 2) for s, raw in zip(waves, signals)]
        if detached:
            from unittest.mock import patch
            wait = torch.cuda.Stream.synchronize
            checked = []
            for state, reference in zip(states, expected, strict=True):
                with patch.object(torch.cuda.Stream, "synchronize", autospec=True, side_effect=wait) as fence:
                    try:
                        next(state)
                    except StopIteration as done:
                        actual = done.value
                    else:
                        raise AssertionError("unattached encoder yielded")
                checked.append(dict(elements=exact_elements(actual, reference), host_fences=fence.call_count))
            return dict(detached=True, checked=checked, input_bytes=sizes, window_edges=edge_cases)
        hint.write_bytes(b"\1")
        boundaries = [next(state) for state in states[:3]]
        if waveform_handoff:
            for i, boundary in enumerate(boundaries):
                assert boundary["phase"] == "asr_waveform_ready"
                assert boundary["work"]["count"] == 0
                assert boundary["telemetry"]["session_allocated_bytes"] == {
                    model.cuda_domain: waves[i].untyped_storage().nbytes(), "cpu:0": len(signals[i]) * 2}
            states[1].close()
            assert next(states[3])["phase"] == "asr_waveform_ready"
            layers = [next(states[i]) for i in (0, 2, 3)]
            states[3].close()
        elif provider == "whisper.waveform.feature-handoff":
            for i, boundary in enumerate(boundaries):
                features = mel(waves[i])
                assert boundary["phase"] == "asr_features"
                assert boundary["work"] == dict(unit="mel_frames", count=features.shape[-1])
                assert boundary["telemetry"]["session_allocated_bytes"][model.cuda_domain] == features.numel() * features.element_size()
            states[1].close()
            layers = [next(states[i]) for i in (2, 0)]
        else:
            layers = boundaries
            states[1].close()
        selection = options["encoder_layer_boundary"]
        cuts = [selection] if isinstance(selection, int) else selection
        observed = []
        for index, cut in enumerate(cuts):
            if index:
                layers = [next(states[i]) for i in (2, 0)]
            phase = "asr_encoder_layers" if cut else "asr_encoder_input"
            work = (dict(unit="layers", count=cut - (cuts[index - 1] if index else 0))
                    if cut else dict(unit="audio_samples", count=capacity))
            assert all(row["phase"] == phase and row["work"] == work for row in layers), layers
            observed.append(dict(phase=phase, work=work))

        hint.write_bytes(b"\0")
        checked = []
        for i in ((2, 0) if waveform_handoff else (3, 2, 0)):
            try:
                next(states[i])
            except StopIteration as done:
                result = done.value
            else:
                raise AssertionError("unexpected additional yield")
            checked.append(dict(session=i, exact_elements=exact_elements(result, expected[i])))
        if snapshot_check:
            assert copies
            snapshot_check["interleaved_snapshot_copy_bytes"] = copies
        return dict(checked=checked, **snapshot_check, input_bytes=sizes, window_edges=edge_cases, cancelled_session=1, boundaries=boundaries, observed_cuts=observed,
                    cancelled_at_layer=[3] if waveform_handoff else [1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("package", "wav", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--waveform-handoff", action="store_true")
    parser.add_argument("--detached", action="store_true", help="count explicit stream waits without a dispatcher")
    parser.add_argument("--timed-repeats", type=int, default=0, help="time a synchronized pause and resume at input convolution")
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.package, args.wav, args.waveform_handoff, args.detached, args.timed_repeats), indent=2) + "\n")
