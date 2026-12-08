"""Reference images and warm standalone calls using the upstream DDIM pipeline."""

import json
from pathlib import Path
import sys
from time import perf_counter

import torch
import diffusers
from diffusers import DDIMPipeline, DDIMScheduler

from runner import digest, model


def run(checkpoint, cases):
    sampler = DDIMPipeline(unet=model(checkpoint), scheduler=DDIMScheduler.from_pretrained(
        checkpoint, local_files_only=True)).to("cuda")
    sampler.set_progress_bar_config(disable=True)
    rows = []
    for seed, steps in [cases[0], *cases]:
        generator = torch.Generator(device="cuda").manual_seed(seed)
        start = perf_counter()
        image = sampler(num_inference_steps=steps, generator=generator, eta=0, output_type="np").images
        rows.append(dict(seed=seed, steps=steps, image_sha256=digest(image), ms=(perf_counter() - start) * 1000))
    return dict(samples=rows[1:], torch=str(torch.__version__), diffusers=diffusers.__version__,
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name())


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]), json.loads(sys.argv[2]))))
