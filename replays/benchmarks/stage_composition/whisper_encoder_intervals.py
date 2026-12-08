"""Time the speech encoder on the device separately from host dispatch and waveform preparation."""

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns, sleep
import wave


def measure(package, wav, split, repeats, quiet_repeats, quiet_seconds):
    sys.path.insert(0, str(package / "worker"))
    _REPO = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_REPO / "src/platform/python"), str(_REPO / "src")]
    import numpy as np
    import torch
    from worker import load
    from whisper_stage_worker import waveform_frontend

    manifest = json.loads((package / "muxrt_model.json").read_text())
    target = manifest["targets"]["cuda"]
    options = {k: str(package / v.removeprefix("@release/")) if isinstance(v, str) and v.startswith("@release/") else v
               for k, v in target["worker_options"].items()}
    device = "cuda:" + os.environ["CUDA_VISIBLE_DEVICES"]
    plan = dict(tasks=manifest["tasks"], compute=[device], options=options,
                resident_mib={device: target["resident_mib"]["$device"]})
    model = load(plan).model
    if not 0 < split < model.encoder_layers:
        raise ValueError("choose an interior layer for the timing intervals")
    with wave.open(str(wav)) as source:
        pcm = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype("float32") / 32768
    prepare, mel = waveform_frontend(model.features, torch)
    stages = [("log_mel", mel), ("input_convolutions", model.encoder_input),
              ("first_layers", lambda x: model.encoder_layers_forward(x, 0, split)),
              ("remaining_layers", lambda x: model.encoder_layers_forward(x, split, model.encoder_layers)),
              ("cross_kv", model.encoder_output)]
    with torch.inference_mode():
        sample = prepare(pcm, 16000, "pt").input_features.cuda()
        expected = model.encode(mel(sample))
        torch.cuda.synchronize()
        segments = []
        value = sample
        for _, operation in stages:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                value = operation(value)
            # The next capture reads this storage. Keep it alive across every replay.
            segments.append((graph, value))
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in stages]

        def trial():
            begin = perf_counter_ns()
            for (graph, _), (start, end) in zip(segments, events):
                start.record()
                graph.replay()
                end.record()
            events[-1][1].synchronize()
            wall_ms = (perf_counter_ns() - begin) / 1e6
            return dict(device_ms=[start.elapsed_time(end) for start, end in events], wall_ms=wall_ms)

        for _ in range(12):
            trial()
        warm = [trial() for _ in range(repeats)]
        spaced = []
        for _ in range(quiet_repeats):
            sleep(quiet_seconds)
            spaced.append(trial())
        checked = 0
        for pair, reference in zip(value, expected, strict=True):
            for item, ref in zip(pair, reference, strict=True):
                assert torch.equal(item, ref)
                checked += item.numel()
        return dict(device=device, split=split, stages=[name for name, _ in stages],
                    warm=warm, spaced=spaced, quiet_seconds=quiet_seconds, exact_cross_kv_elements=checked)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "wav", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--split", required=True, type=int)
    cli.add_argument("--repeats", type=int, default=80)
    cli.add_argument("--quiet-repeats", type=int, default=8)
    cli.add_argument("--quiet-seconds", type=float, default=2)
    args = cli.parse_args()
    data = measure(args.package.resolve(), args.wav, args.split, args.repeats, args.quiet_repeats, args.quiet_seconds)
    args.output.write_text(json.dumps(data, indent=2) + "\n")
