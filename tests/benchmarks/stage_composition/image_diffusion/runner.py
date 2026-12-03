"""Optional CUDA qualification package for a pretrained Diffusers image denoiser."""

import hashlib
from types import SimpleNamespace

import torch
from diffusers import DDIMScheduler, UNet2DModel


MAX_STEPS = 50


def model(checkpoint):
    return UNet2DModel.from_pretrained(checkpoint, use_safetensors=True, local_files_only=True).eval().cuda()


def digest(images):
    return hashlib.sha256(images.tobytes()).hexdigest()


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
        for count in range(1, MAX_STEPS + 1):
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


class Sampler:
    def __init__(self, checkpoint):
        self.unet = model(checkpoint)
        self.config = DDIMScheduler.load_config(checkpoint, local_files_only=True)
        self.shape = (1, self.unet.config.in_channels, self.unet.config.sample_size, self.unet.config.sample_size)
        self.predict = self.eager
        self.prepared = None

    def eager(self, image, t):
        return self.unet(image, t, return_dict=False)[0]

    @torch.inference_mode()
    def bind_stages(self, selected):
        if "advance" in selected["denoise"]:
            name = selected["denoise"]["advance"]
            if name not in ("cuda.ddim-step", "cuda.ddim-time-table"):
                raise ValueError(name)
            self.prepared = PreparedDDIM(self, pack_time=name == "cuda.ddim-time-table")
            return {"denoise": {"advance": name}}
        name = selected["denoise"]["forward"]
        if name == "cuda.graph":
            self.predict = capture(self.eager, torch.zeros(self.shape, device="cuda"),
                                   torch.zeros((), dtype=torch.long, device="cuda"))
        elif name != "cuda.eager":
            raise ValueError(name)
        return {"denoise": {"forward": name}}

    def open(self, task, data):
        steps = data["steps"]
        if not 1 <= steps <= MAX_STEPS:
            raise ValueError("expected 1 to 50 DDIM steps")
        generator = torch.Generator(device="cuda").manual_seed(data["seed"])
        image = torch.randn(self.shape, device="cuda", generator=generator)
        if self.prepared is not None:
            times, scales = self.prepared.tables[steps]
            return SimpleNamespace(image=image, steps=times, scales=scales, index=0)
        scheduler = DDIMScheduler.from_config(self.config)
        scheduler.set_timesteps(steps)
        return SimpleNamespace(image=image, scheduler=scheduler, steps=scheduler.timesteps.cuda(), index=0)

    @torch.inference_mode()
    def step(self, state):
        if self.prepared is not None:
            self.prepared.update(state)
        else:
            i = state.index
            eps = self.predict(state.image, state.steps[i])
            state.image = state.scheduler.step(eps, state.scheduler.timesteps[i], state.image).prev_sample
        state.index += 1
        result = dict(phase="denoise", work=dict(unit="noise_steps", count=1))
        if state.index == len(state.steps):
            pixels = state.image.div(2).add_(0.5).clamp_(0, 1).permute(0, 2, 3, 1)
            result["output"] = {"image_sha256": digest(pixels.cpu().numpy())}
        else:
            torch.cuda.current_stream().synchronize()
            result["next_phase"] = "denoise"
            result["remaining_steps"] = len(state.steps) - state.index
        return result

    def fixed_warmup(self, plan):
        states = [self.open("sample", dict(seed=i, steps=MAX_STEPS)) for i in range(plan["max_sessions"])]
        for state in states:
            self.step(state)
        return dict(shape=self.shape, sessions=len(states), schedule_steps=MAX_STEPS)


def load(context):
    return Sampler(context["root"] / "checkpoint")
