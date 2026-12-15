"""Generate quality fixtures for the SD 1.5 CUDA worker. No timings."""
import hashlib
import json
from pathlib import Path
import sys

import diffusers
from diffusers import DDIMScheduler, StableDiffusionPipeline
import numpy as np
import torch
import transformers

from sd15_conditioning import PROMPTS


def pipeline(root):
    scheduler = DDIMScheduler.from_pretrained(root / "scheduler", local_files_only=True)
    pipe = StableDiffusionPipeline.from_pretrained(
        root, scheduler=scheduler, torch_dtype=torch.float16, variant="fp16",
        use_safetensors=True, local_files_only=True, safety_checker=None,
        feature_extractor=None, requires_safety_checker=False,
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def latent(index):
    rng = torch.Generator(device="cpu").manual_seed(42 + index)
    return torch.randn((1, 4, 64, 64), generator=rng, dtype=torch.float32).half()


@torch.inference_mode()
def generate(root, out):
    out.mkdir(exist_ok=True, parents=True)
    pipe = pipeline(root)
    meta = dict(diffusers=diffusers.__version__, transformers=transformers.__version__,
                torch=torch.__version__, gpu=torch.cuda.get_device_name(), cases=[])
    for i, prompt in enumerate(PROMPTS):
        initial = latent(i)
        case = dict(prompt=prompt, seed=42+i, sha256={})

        def store(name, data):
            buf = data.detach().cpu().contiguous().numpy()
            assert np.isfinite(buf).all()
            file = out / f"{i}-{name}.npy"
            np.save(file, buf)
            case["sha256"][file.name] = hashlib.sha256(file.read_bytes()).hexdigest()

        def step(_pipe, index, timestep, state):
            if index in (0, 19):
                store(f"step{index+1}", state["latents"])
            return state

        store("initial", initial)
        image = pipe(prompt=prompt, negative_prompt="", height=512, width=512,
                     num_inference_steps=20, guidance_scale=7.5, eta=0.,
                     latents=initial.cuda(), callback_on_step_end=step).images[0]
        assert image.size == (512, 512) and image.mode == "RGB"
        image.save(out / f"{i}.png")
        case["rgb_sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
        meta["cases"].append(case)
    (out / "fixtures.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    generate(Path(sys.argv[1]), Path(sys.argv[2]))
