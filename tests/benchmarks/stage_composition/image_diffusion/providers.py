"""Stage factories shipped by the DDIM qualification package."""

import torch
from diffusers import DDIMScheduler


def capture(fn, *inputs):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn(*inputs)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = fn(*inputs)

    def replay(*values):
        for target, value in zip(inputs, values, strict=True):
            target.copy_(value)
        graph.replay()
        return output

    return replay


class TimeSlice(torch.nn.Module):
    """Read one residual block's precomputed time conditioning from a packed row."""

    def __init__(self, start, width):
        super().__init__()
        self.start, self.width = start, width

    def forward(self, row):
        return row.narrow(1, self.start, self.width)


def bind_time_projections(unet, timesteps):
    from diffusers.models.resnet import ResnetBlock2D

    blocks = [m for m in unet.modules() if isinstance(m, ResnetBlock2D)]
    if unet.config.time_embedding_type != "positional" or unet.class_embedding is not None or not blocks:
        raise ValueError("packed time conditioning requires an unconditional positional UNet")
    widths = [m.time_emb_proj.out_features for m in blocks]
    table = torch.empty(len(timesteps), sum(widths), device="cuda", dtype=unet.dtype)
    times = timesteps.cuda()
    for row in range(len(times)):
        # Preserve the single-image GEMV reduction used in the original model.
        index = times[row:row + 1]
        emb = unet.time_embedding(unet.time_proj(index).to(unet.dtype))
        values = [m.time_emb_proj(emb if m.skip_time_act else m.nonlinearity(emb)) for m in blocks]
        table[row].copy_(torch.cat(values, dim=1)[0])
    unet.time_proj = torch.nn.Embedding.from_pretrained(table)
    unet.time_embedding = torch.nn.Identity()
    offset = 0
    for block, width in zip(blocks, widths, strict=True):
        block.skip_time_act = True
        block.time_emb_proj = TimeSlice(offset, width)
        offset += width


class PreparedDDIM:
    """Read-only per-length timetables and one instance-owned full-step CUDA graph."""

    def __init__(self, sampler, pack_time):
        schedule = DDIMScheduler.from_config(sampler.config)
        cfg = schedule.config
        if cfg.prediction_type != "epsilon" or cfg.thresholding:
            raise ValueError("the captured DDIM step requires epsilon prediction without thresholding")
        schedules = {}
        for count in range(1, sampler.max_steps + 1):
            schedule.set_timesteps(count)
            times = schedule.timesteps
            previous = times - cfg.num_train_timesteps // count
            alpha = schedule.alphas_cumprod[times]
            before = torch.where(previous >= 0, schedule.alphas_cumprod[previous.clamp_min(0)],
                                 schedule.final_alpha_cumprod)
            # The upstream CUDA division by a host scalar multiplies by its rounded reciprocal.
            scales = torch.stack((alpha.sqrt().reciprocal(), (1 - alpha).sqrt(), before.sqrt(), (1 - before).sqrt()), dim=1)
            schedules[count] = times, scales
        if pack_time:
            # Only materialize time projections reachable under the admitted schedules.
            used = torch.cat([times for times, _ in schedules.values()]).unique(sorted=True)
            bind_time_projections(sampler.unet, used)
        self.tables = {
            count: ((torch.searchsorted(used, times) if pack_time else times).cuda(), scales.cuda())
            for count, (times, scales) in schedules.items()
        }

        def advance(image, time, scales):
            noise = sampler.eager(image, time)
            inverse_signal, residual, next_signal, next_residual = scales.unbind()
            clean = (image - noise * residual) * inverse_signal
            if cfg.clip_sample:
                clean = clean.clamp(-cfg.clip_sample_range, cfg.clip_sample_range)
            return next_signal * clean + next_residual * noise

        self.replay = capture(advance, torch.zeros(sampler.shape, device="cuda"),
                              torch.zeros((), dtype=torch.long, device="cuda"), torch.ones(4, device="cuda"))

    def update(self, state):
        result = self.replay(state.image, state.steps[state.index], state.scales[state.index])
        state.image.copy_(result)


def eager_forward(sampler):
    return sampler.eager


def graph_forward(sampler):
    return capture(sampler.eager, torch.zeros(sampler.shape, device="cuda"),
                   torch.zeros((), dtype=torch.long, device="cuda"))


def graph_step(sampler):
    return PreparedDDIM(sampler, pack_time=False)


def table_step(sampler):
    return PreparedDDIM(sampler, pack_time=True)
