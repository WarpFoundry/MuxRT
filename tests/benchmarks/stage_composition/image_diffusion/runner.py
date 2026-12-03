"""Optional CUDA qualification package for a pretrained Diffusers image denoiser."""

import hashlib
from types import SimpleNamespace

import torch
from diffusers import DDIMScheduler, UNet2DModel


def model(checkpoint):
    return UNet2DModel.from_pretrained(checkpoint, use_safetensors=True, local_files_only=True).eval().cuda()


def digest(images):
    return hashlib.sha256(images.tobytes()).hexdigest()


class Sampler:
    def __init__(self, checkpoint):
        self.unet = model(checkpoint)
        self.config = DDIMScheduler.load_config(checkpoint, local_files_only=True)
        self.shape = (1, self.unet.config.in_channels, self.unet.config.sample_size, self.unet.config.sample_size)
        self.predict = self.eager

    def eager(self, image, t):
        return self.unet(image, t, return_dict=False)[0]

    @torch.inference_mode()
    def bind_stages(self, selected):
        name = selected["denoise"]["forward"]
        if name == "cuda.graph":
            x = torch.zeros(self.shape, device="cuda")
            t = torch.zeros((), dtype=torch.long, device="cuda")
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self.eager(x, t)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = self.eager(x, t)

            def predict(image, timestep):
                x.copy_(image)
                t.copy_(timestep)
                graph.replay()
                return out

            self.predict = predict
        elif name != "cuda.eager":
            raise ValueError(name)
        return {"denoise": {"forward": name}}

    def open(self, task, data):
        steps = data["steps"]
        if not 1 <= steps <= 50:
            raise ValueError("expected 1 to 50 DDIM steps")
        scheduler = DDIMScheduler.from_config(self.config)
        scheduler.set_timesteps(steps)
        generator = torch.Generator(device="cuda").manual_seed(data["seed"])
        return SimpleNamespace(image=torch.randn(self.shape, device="cuda", generator=generator),
                               scheduler=scheduler, steps=scheduler.timesteps.cuda(), index=0)

    @torch.inference_mode()
    def step(self, state):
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

    def fixed_warmup(self, plan):
        states = [self.open("sample", dict(seed=i, steps=50)) for i in range(plan["max_sessions"])]
        for state in states:
            self.step(state)
        return dict(shape=self.shape, sessions=len(states), schedule_steps=50)


def load(context):
    return Sampler(context["root"] / "checkpoint")
