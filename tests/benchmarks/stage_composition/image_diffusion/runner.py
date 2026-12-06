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


class Sampler:
    max_steps = MAX_STEPS

    def __init__(self, checkpoint, providers):
        self.providers = providers
        self.unet = model(checkpoint)
        self.config = DDIMScheduler.load_config(checkpoint, local_files_only=True)
        self.shape = (1, self.unet.config.in_channels, self.unet.config.sample_size, self.unet.config.sample_size)
        self.predict = self.eager
        self.prepared = None
        self.turn = None

    def eager(self, image, t):
        return self.unet(image, t, return_dict=False)[0]

    @torch.inference_mode()
    def bind_stages(self, selected):
        bound = {}
        for slot, provider in selected["denoise"].items():
            factory = self.providers["denoise"][slot]
            if slot == "advance":
                self.prepared = factory(self)
            elif slot == "turn":
                self.turn = factory(self.committed_step, phase="denoise", max_steps=4)
            elif slot == "forward":
                self.predict = factory(self)
            else:
                raise ValueError(f"unsupported denoiser slot {slot}")
            bound[slot] = provider
        return {"denoise": bound}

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
    def committed_step(self, state):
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
        return result

    def step(self, state):
        return self.step_with_budget(state, None)

    def step_with_budget(self, state, budget_ms):
        result = self.turn(state, budget_ms) if self.turn is not None else self.committed_step(state)
        if "output" not in result:
            result["remaining_steps"] = len(state.steps) - state.index
        return result

    def fixed_warmup(self, plan):
        states = [self.open("sample", dict(seed=i, steps=MAX_STEPS)) for i in range(plan["max_sessions"])]
        for state in states:
            self.step(state)
        return dict(shape=self.shape, sessions=len(states), schedule_steps=MAX_STEPS)


def load(context):
    return Sampler(context["root"] / "checkpoint", context.get("stage_providers", {}))
