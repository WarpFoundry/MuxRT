"""Capture a release-selected sequence of encoder graphs with session-owned handoffs."""

from contextlib import contextmanager

from runtime import cooperation


def layer_boundaries(selection, depth):
    cuts = [selection] if type(selection) is int else selection
    if not isinstance(cuts, (list, tuple)) or not cuts or any(
        type(i) is not int or not 0 <= i < depth for i in cuts
    ) or any(a >= b for a, b in zip(cuts, cuts[1:])):
        raise ValueError("encoder boundaries must be strictly increasing layer offsets below its depth")
    return tuple(cuts)


def bind(backend, split, prepare, log_mel, *, yield_before_encoding=False, compact_waveform=False, split_features=False, snapshot_factory=None):
    model = backend.model
    torch = backend.torch
    if backend.managed is not None:
        raise ValueError("encoder graph capture requires resident weights")
    depth = model.encoder_layers
    cuts = layer_boundaries(split, depth)
    # Older hosts expose only the current bit, so retain their completion fence.
    check_live_hint = getattr(cooperation, "yield_channel_attached", lambda: True)()
    if compact_waveform:
        from functools import partial
        capacity = model.features.n_samples
        model.features = partial(prepare, padded=False)
    else:
        model.features = prepare
    graphs = []
    outputs = []
    slots = []
    samples = None
    previous_length = 0

    def write_waveform(waveform):
        nonlocal previous_length
        if compact_waveform:
            length = waveform.numel()
            samples[:length].copy_(waveform)
            if length < previous_length:
                samples[length:previous_length].zero_()
            previous_length = length
        else:
            samples.copy_(waveform)

    # A feature graph ends before convolution; all later cuts count encoder layers.
    graph_cuts = (None, *cuts) if split_features else cuts

    def segment(value, index, start, end):
        if end is None:
            return log_mel(value)
        if index == int(split_features):
            value = model.encoder_input(value if split_features else log_mel(value))
        value = model.encoder_layers_forward(value, start, end)
        return model.encoder_output(value) if end == depth else value

    def capture(waveform):
        nonlocal samples
        if compact_waveform:
            samples = waveform.new_zeros(capacity)
            write_waveform(waveform)
        else:
            samples = waveform.clone()
        ranges = list(zip((0, *cuts), (*cuts, depth)))
        if split_features:
            ranges.insert(0, (0, None))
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

        if snapshot_factory is not None:
            slots.extend(snapshot_factory(hidden, reserve=torch.empty_like, copy=torch.Tensor.copy_)
                         for hidden in outputs[:-1])

    def replay_cut(index):
        if slots:
            slots[index].before_write()
        graphs[index].replay()

    @contextmanager
    def hold(index):
        if slots:
            with slots[index].hold() as saved:
                yield saved
        else:
            hidden = outputs[index]
            saved = hidden.clone()
            yield saved
            hidden.copy_(saved)

    def finish():
        graphs[-1].replay()
        return [tuple(t.clone() for t in pair) for pair in outputs[-1]]

    def warmup(waveform):
        if samples is None:
            capture(waveform)
        write_waveform(waveform)
        for index in range(len(graphs) - 1):
            replay_cut(index)
            # Exercise the worst-case save and restore while profiling a fixed grant.
            with hold(index):
                if slots:
                    slots[index].before_write()
        return finish()

    def turns(waveform, pcm_bytes):
        if yield_before_encoding and cooperation.yield_requested():
            yield dict(phase="asr_waveform_ready", next_phase="asr_encode",
                       work=dict(unit="audio_samples", count=0),
                       telemetry=dict(session_allocated_bytes={
                           model.cuda_domain: waveform.untyped_storage().nbytes(), "cpu:0": pcm_bytes}))
        write_waveform(waveform)
        del waveform
        reported = 0
        for index, cut in enumerate(graph_cuts):
            replay_cut(index)
            if not check_live_hint:
                continue
            torch.cuda.current_stream().synchronize()
            if cooperation.yield_requested():
                hidden = outputs[index]
                if cut is None:
                    phase, work = "asr_features", dict(unit="mel_frames", count=hidden.shape[-1])
                elif cut == 0:
                    phase, work = "asr_encoder_input", dict(unit="audio_samples", count=samples.numel())
                else:
                    phase, work = "asr_encoder_layers", dict(unit="layers", count=cut - reported)
                with hold(index) as saved:
                    yield dict(phase=phase, next_phase="asr_encode", work=work,
                               telemetry=dict(session_allocated_bytes={
                                   model.cuda_domain: saved.untyped_storage().nbytes(), "cpu:0": pcm_bytes}))
                del saved
                if cut is not None:
                    reported = cut
        return finish()

    model.encode, model.encode_turns = warmup, turns


def bind_waveform_handoff(backend, split, prepare, log_mel):
    bind(backend, split, prepare, log_mel, yield_before_encoding=True)


def bind_compact_waveform(backend, split, prepare, log_mel):
    """Copy only valid samples to the resident graph's zero-padded input window."""
    bind(backend, split, prepare, log_mel, compact_waveform=True)


def bind_feature_handoff(backend, split, prepare, log_mel):
    """Allow a waiting peer to run between feature extraction and input convolution."""
    bind(backend, split, prepare, log_mel, split_features=True)
