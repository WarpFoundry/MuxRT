"""Package-local waveform encoder with one cooperative boundary between CUDA graphs."""

from runtime.cooperation import yield_requested


def bind(backend, split, prepare, log_mel, *, yield_before_encoding=False):
    model = backend.model
    torch = backend.torch
    if backend.managed is not None or not 0 < split < model.encoder_layers:
        raise ValueError("split capture requires resident weights and an interior encoder boundary")
    model.features = prepare
    depth = model.encoder_layers
    first_graph = last_graph = samples = hidden = cross = None

    def first(waveform):
        return model.encoder_layers_forward(model.encoder_input(log_mel(waveform)), 0, split)

    def last(features):
        return model.encoder_output(model.encoder_layers_forward(features, split, depth))

    def capture(waveform):
        nonlocal first_graph, last_graph, samples, hidden, cross
        samples = waveform.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            last(first(samples))
        torch.cuda.current_stream().wait_stream(stream)
        first_graph, last_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(first_graph):
            hidden = first(samples)
        with torch.cuda.graph(last_graph):
            cross = last(hidden)

    def finish():
        last_graph.replay()
        return [tuple(t.clone() for t in pair) for pair in cross]

    def warmup(waveform):
        if first_graph is None:
            capture(waveform)
        samples.copy_(waveform)
        first_graph.replay()
        # Exercise the session-owned buffer used when the first graph yields.
        saved = hidden.clone()
        hidden.copy_(saved)
        return finish()

    def turns(waveform, pcm_bytes):
        if yield_before_encoding and yield_requested():
            yield dict(phase="asr_waveform_ready", next_phase="asr_encode",
                       work=dict(unit="audio_samples", count=0),
                       telemetry=dict(session_allocated_bytes={
                           model.cuda_domain: waveform.untyped_storage().nbytes(), "cpu:0": pcm_bytes}))
        samples.copy_(waveform)
        del waveform
        first_graph.replay()
        # A request can arrive while the first graph is running on the device.
        torch.cuda.current_stream().synchronize()
        if yield_requested():
            saved = hidden.clone()
            yield dict(phase="asr_encoder_layers", next_phase="asr_encode",
                       work=dict(unit="layers", count=split),
                       telemetry=dict(session_allocated_bytes={
                           model.cuda_domain: saved.untyped_storage().nbytes(),
                           "cpu:0": pcm_bytes}))
            hidden.copy_(saved)
            del saved
        return finish()

    model.encode, model.encode_turns = warmup, turns


def bind_waveform_handoff(backend, split, prepare, log_mel):
    bind(backend, split, prepare, log_mel, yield_before_encoding=True)
