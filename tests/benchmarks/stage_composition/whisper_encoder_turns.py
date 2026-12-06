"""Capture a release-selected sequence of encoder graphs with session-owned handoffs."""

from runtime import cooperation


def layer_boundaries(selection, depth):
    cuts = [selection] if type(selection) is int else selection
    if not isinstance(cuts, (list, tuple)) or not cuts or any(
        type(i) is not int or not 0 <= i < depth for i in cuts
    ) or any(a >= b for a, b in zip(cuts, cuts[1:])):
        raise ValueError("encoder boundaries must be strictly increasing layer offsets below its depth")
    return tuple(cuts)


def bind(backend, split, prepare, log_mel, *, yield_before_encoding=False):
    model = backend.model
    torch = backend.torch
    if backend.managed is not None:
        raise ValueError("encoder graph capture requires resident weights")
    depth = model.encoder_layers
    cuts = layer_boundaries(split, depth)
    # Older hosts expose only the current bit, so retain their completion fence.
    check_live_hint = getattr(cooperation, "yield_channel_attached", lambda: True)()
    model.features = prepare
    graphs = []
    outputs = []
    samples = None

    def segment(value, index, start, end):
        if index == 0:
            value = model.encoder_input(log_mel(value))
        value = model.encoder_layers_forward(value, start, end)
        return model.encoder_output(value) if end == depth else value

    def capture(waveform):
        nonlocal samples
        samples = waveform.clone()
        ranges = list(zip((0, *cuts), (*cuts, depth)))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            value = samples
            for i, (start, end) in enumerate(ranges):
                value = segment(value, i, start, end)
        torch.cuda.current_stream().wait_stream(stream)
        value = samples
        for i, (start, end) in enumerate(ranges):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                value = segment(value, i, start, end)
            graphs.append(graph)
            outputs.append(value)

    def finish():
        graphs[-1].replay()
        return [tuple(t.clone() for t in pair) for pair in outputs[-1]]

    def warmup(waveform):
        if samples is None:
            capture(waveform)
        samples.copy_(waveform)
        for graph, hidden in zip(graphs[:-1], outputs[:-1]):
            graph.replay()
            saved = hidden.clone()
            hidden.copy_(saved)
            del saved
        return finish()

    def turns(waveform, pcm_bytes):
        if yield_before_encoding and cooperation.yield_requested():
            yield dict(phase="asr_waveform_ready", next_phase="asr_encode",
                       work=dict(unit="audio_samples", count=0),
                       telemetry=dict(session_allocated_bytes={
                           model.cuda_domain: waveform.untyped_storage().nbytes(), "cpu:0": pcm_bytes}))
        samples.copy_(waveform)
        del waveform
        reported = 0
        for index, cut in enumerate(cuts):
            graphs[index].replay()
            if not check_live_hint:
                continue
            torch.cuda.current_stream().synchronize()
            if cooperation.yield_requested():
                hidden = outputs[index]
                saved = hidden.clone()
                yield dict(phase="asr_encoder_layers" if cut else "asr_encoder_input", next_phase="asr_encode",
                           work=dict(unit="layers", count=cut - reported) if cut else
                           dict(unit="audio_samples", count=samples.numel()),
                           telemetry=dict(session_allocated_bytes={
                               model.cuda_domain: saved.untyped_storage().nbytes(), "cpu:0": pcm_bytes}))
                hidden.copy_(saved)
                del saved
                reported = cut
        return finish()

    model.encode, model.encode_turns = warmup, turns


def bind_waveform_handoff(backend, split, prepare, log_mel):
    bind(backend, split, prepare, log_mel, yield_before_encoding=True)
