"""Whisper regression package selecting encoder and greedy-decoder providers at load."""

from types import SimpleNamespace

def waveform_frontend(extractor, torch):
    import numpy as np

    # Keep the checkpoint's filter bank, padding length and frame spacing.
    filters = torch.as_tensor(
        extractor.mel_filters.T.copy(), dtype=torch.float32, device="cuda"
    )
    window = torch.hann_window(extractor.n_fft, device="cuda")

    def prepare(samples, sampling_rate, return_tensors):
        if sampling_rate != extractor.sampling_rate or return_tensors != "pt":
            raise ValueError("unexpected audio format")
        padded = np.zeros(extractor.n_samples, dtype=np.float32)
        padded[: len(samples)] = samples
        return SimpleNamespace(input_features=torch.from_numpy(padded))

    def log_mel(waveform):
        fft = torch.stft(
            waveform,
            n_fft=extractor.n_fft,
            hop_length=extractor.hop_length,
            window=window,
            return_complex=True,
        )
        power = fft[:, :-1].abs().square()
        mel = (filters @ power).clamp_min_(1e-10).log10_()
        return torch.maximum(mel, mel.amax() - 8).add_(4).mul_(0.25).unsqueeze(0)

    return prepare, log_mel


def graph_encoder(backend, waveform):
    torch = backend.torch
    if backend.managed is not None:
        raise ValueError("encoder capture requires resident weights")
    encoder = backend.model.encode
    eager = encoder
    if waveform:
        prepare, log_mel = waveform_frontend(backend.model.features, torch)
        backend.model.features = prepare

        def eager(samples):
            return encoder(log_mel(samples))

    graph = static_input = static_output = None

    def forward(features):
        nonlocal graph, static_input, static_output
        # The release's fixed warmup calls the encoder with its boundary shape.
        if graph is None:
            static_input = features.clone()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                eager(static_input)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_output = eager(static_input)
        if features.shape != static_input.shape:
            return eager(features)
        static_input.copy_(features)
        graph.replay()
        # Sessions own their cross-attention KV after the next graph replay.
        return [tuple(t.clone() for t in pair) for pair in static_output]

    return forward


def decoder_turns(backend, limit, report_once=False):
    from time import perf_counter
    from runtime.cooperation import yield_requested

    step = backend.step

    def advance(session, budget_ms, single):
        started = perf_counter()
        deadline = started + budget_ms * 0.001
        result = single(session)
        tokens = result.get("tokens", 0)
        for _ in range(1, limit):
            if result.get("next_phase") != "asr_decode" or result["phase"] != "asr_decode":
                break
            now = perf_counter()
            if now + (now - started) >= deadline or yield_requested():
                break
            started = now
            result = single(session)
            tokens += result.get("tokens", 0)
        if tokens:
            result["tokens"] = tokens
        return result

    if report_once:
        if backend.managed is not None:
            raise ValueError("turn-level reporting requires resident decoder weights")

        def run(session, budget_ms):
            def turn():
                yield advance(session, budget_ms, next)
            # The package backend synchronizes its stream and samples memory once
            # after this iterator returns the complete turn to MuxRT.
            return step(turn())
        return run
    return lambda session, budget_ms: advance(session, budget_ms, step)


def load_staged(plan):
    from worker import load

    backend = load(plan)
    model = backend.model

    def bind_stages(selected):
        applied = {}
        for stage, slots in selected.items():
            for slot, provider in slots.items():
                if (stage, slot) == ("encode", "forward"):
                    # Keep the package's complete encoder as one callable.
                    if provider in ("whisper.audio.graph", "whisper.waveform.graph"):
                        model.encode = graph_encoder(
                            backend, provider == "whisper.waveform.graph"
                        )
                    elif provider == "whisper.waveform.split-graph":
                        from whisper_encoder_turns import bind
                        prepare, log_mel = waveform_frontend(model.features, backend.torch)
                        bind(backend, plan["options"]["encoder_layer_boundary"], prepare, log_mel)
                    elif provider != "whisper.audio":
                        raise ValueError(f"unknown Whisper encoder {provider}")
                elif (stage, slot) == ("decode", "turn") and provider in (
                    "whisper.decoder.bounded-turn", "whisper.decoder.turn-report"
                ):
                    backend.step_with_budget = decoder_turns(
                        backend, plan["options"]["decoder_turn_steps"], provider == "whisper.decoder.turn-report"
                    )
                elif (stage, slot, provider) == (
                    "decode",
                    "selection",
                    "whisper.greedy.cuda",
                ):
                    # Advanced indexing accepts device indices. Materializing them
                    # once removes a host-to-device copy from each decode iteration.
                    for name in ("suppress_tokens", "begin_suppress_tokens"):
                        model.gen[name] = backend.torch.tensor(
                            model.gen[name], dtype=backend.torch.long, device="cuda"
                        )
                else:
                    raise ValueError(
                        f"unsupported Whisper stage provider {stage}.{slot}: {provider}"
                    )
                applied.setdefault(stage, {})[slot] = provider
        return applied

    backend.bind_stages = bind_stages
    return backend


if __name__ == "__main__":
    from worker import serve

    serve(load_staged)
