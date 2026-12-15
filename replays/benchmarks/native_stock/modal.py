"""External CUDA regression. No framework runs inside the native workers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter
import wave

from tokenizers import Tokenizer


def reference(model):
    import diffusers
    import torch
    net = diffusers.UNet2DModel.from_pretrained(model, local_files_only=True).cuda().eval()
    scheduler = diffusers.DDIMScheduler.from_pretrained(model, local_files_only=True)
    samples = {}
    with torch.inference_mode():
        for count in (1, 8, 50):
            scheduler.set_timesteps(count)
            gen = torch.Generator(device="cuda").manual_seed(42)
            x = torch.randn((1, 3, 32, 32), generator=gen, device="cuda")
            initial = x.flatten().tolist()
            for t in scheduler.timesteps:
                noise = net(x, t).sample
                x = scheduler.step(noise, t, x, eta=0).prev_sample
            y = ((x / 2 + 0.5).clamp(0, 1) * 255).round().int().permute(0, 2, 3, 1)
            samples[count] = initial, y.flatten().tolist()
    del net
    torch.cuda.empty_cache()
    return dict(diffusers=diffusers.__version__, torch=torch.__version__), samples


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "omni", "ddpm", "wav"):
        p.add_argument(name, type=Path)
    p.add_argument("--prefill-chunk", type=int)
    args = p.parse_args()
    binary = args.archive/"bin/muxrt"
    os.environ.pop("MUXRT_MODEL_PLUGINS", None)
    tokenizer = Tokenizer.from_file(str(args.omni/"tokenizer.json"))
    desc = json.loads((args.archive/"plugins/omni/plugin.json").read_text())
    with wave.open(str(args.wav)) as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
            raise ValueError("expected mono PCM16 at 16 kHz")
        pcm = f.readframes(64000)
    digest = hashlib.sha256(pcm).hexdigest()
    if digest != "c938465227d05ea0d579939a96f0f65e65c345213bcef25e8b2ef1e0f5be3cbd":
        raise ValueError("expected JFK regression audio")
    versions, samples = reference(args.ddpm)
    jobs = []
    expected = {}
    for steps, (noise, pixels) in samples.items():
        key = f"steps-{steps}"
        jobs.append(dict(id=key, model=args.ddpm.name, task="diffuse", trace=True,
                         input=dict(noise=noise, steps=steps)))
        expected[key] = pixels
    red = [255, 0, 0]*112*112
    blue = [0, 0, 255]*112*112
    inputs = [
        ("red", "What is the dominant color?", dict(rgb=red), "red"),
        ("blue", "What is the dominant color?", dict(rgb=blue), "blue"),
        ("audio", "Transcribe this recording.", dict(pcm=list(pcm)), "fellow americans"),
        ("both", "What color is the image and what do you hear?",
         dict(pcm=list(pcm), rgb=red), "red"),
    ]
    for key, prompt, media, phrase in inputs:
        tags = "".join(desc["attachments"][k] for k in sorted(media))
        ids = tokenizer.encode(desc["prefix"] + tags + prompt + desc["suffix"],
                               add_special_tokens=False).ids
        jobs.append(dict(id=key, model=args.omni.name, task="generate", trace=True,
                         input=dict(input_ids=ids, max_new_tokens=32, attachments=media,
                                    stop_ids=[tokenizer.token_to_id(s) for s in desc["stops"]])))
        if args.prefill_chunk is not None:
            jobs[-1]["input"]["prefill_chunk"] = args.prefill_chunk
        expected[key] = phrase

    result = dict(versions=versions, pcm_sha256=digest, outputs={})
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        models = []
        for name, cp in (("image", args.ddpm), ("thinker", args.omni)):
            subprocess.run([binary, "import", cp, root/name], stdout=subprocess.DEVNULL, check=True)
            models.append(dict(path=f"{name}/package", device="gpu", prewarm=True))
        cfg = root/"deploy.json"
        cfg.write_text(json.dumps(dict(models=models)))
        # Interleave denoising jobs and multimodal prompts.
        requests = [jobs[i] for i in (2, 3, 1, 4, 0, 5, 6)]
        before = perf_counter()
        raw = subprocess.check_output([binary, "run", cfg], text=True,
                                      input="".join(json.dumps(j)+"\n" for j in requests))
        result["service_seconds"] = perf_counter()-before
        for row in map(json.loads, raw.splitlines()):
            key = row["id"]
            if "ok" not in row:
                raise RuntimeError(f"{key}: {row.get('error', 'missing output')}")
            control = expected.pop(key)
            output = row["ok"]
            phases = [step["phase"] for step in row["trace"]]
            if isinstance(control, list):
                if len(output["rgb"]) != 3072 or phases != ["denoise"]*int(key.split("-")[1]):
                    raise ValueError("incorrect output or denoising steps")
                errors = [abs(a-b) for a,b in zip(output["rgb"], control)]
                if max(errors) > 2:
                    raise ValueError(f"{key}: maximum byte error {max(errors)}")
                summary = dict(max_abs=max(errors), mean_abs=sum(errors)/3072,
                               rgb_sha256=hashlib.sha256(bytes(output["rgb"])).hexdigest())
            else:
                text = tokenizer.decode(output["token_ids"], skip_special_tokens=True)
                if control not in text.lower() or (key == "both" and not any(w in text.lower() for w in ("speech", "speaking"))):
                    raise ValueError(f"{key}: unexpected answer {text}")
                summary = dict(text=text, tokens=output["token_ids"])
            result["outputs"][key] = dict(**summary, phases=phases)
        if expected:
            raise ValueError("missing responses")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
