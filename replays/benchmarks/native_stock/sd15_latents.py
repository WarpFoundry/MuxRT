"""Compare all FP16 denoising steps and decoded pixels for two SD 1.5 probes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np

PROMPTS = ("a lighthouse on a rocky coast", "a wooden cabin by a lake")
STEPS, LATENT, RGB = 20, 32768, 512*512*3


def digest(data):
    return hashlib.sha256(data).hexdigest()


def compare(control, candidate):
    stride = STEPS*LATENT+RGB
    if len(control) != len(candidate) or len(control) != len(PROMPTS)*stride:
        raise ValueError("incomplete SD 1.5 probe output")
    results = []
    for i, prompt in enumerate(PROMPTS):
        offset = i*stride
        hashes = []
        for step in range(STEPS+1):
            start = offset+step*LATENT
            end = start+(LATENT if step < STEPS else RGB)
            if control[start:end] != candidate[start:end]:
                kind = f"latent at step {step+1}" if step < STEPS else "RGB"
                raise ValueError(f"prompt {i} differs in {kind}")
            if step < STEPS:
                hashes.append(digest(control[start:end]))
        results.append(dict(prompt=prompt, latents_sha256=hashes, rgb_sha256=digest(control[end-RGB:end])))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "baseline", "candidate"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    seed = 193
    noise = np.random.default_rng(seed).standard_normal((len(PROMPTS), LATENT//2)).astype("<f2").tobytes()
    outputs = [subprocess.check_output([probe, args.checkpoint, *PROMPTS], input=noise,
                                       env=dict(os.environ, MUXRT_TEST_ALL_LATENTS="1"), timeout=180)
               for probe in (args.baseline, args.candidate)]
    print(json.dumps(dict(seed=seed, noise_sha256=digest(noise), cases=compare(*outputs)), indent=2))


if __name__ == "__main__":
    main()
