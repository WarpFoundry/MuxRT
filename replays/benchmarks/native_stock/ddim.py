"""External single-request timing, separate processes for both runtimes."""
import argparse
import json
import os
from pathlib import Path
import random
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter


def native(args, root, noise):
    os.environ.pop("MUXRT_MODEL_PLUGINS", None)
    binary = args.archive/"bin/muxrt"
    dest = root/"installed"
    subprocess.run([binary, "import", args.model, dest], check=True, stdout=subprocess.DEVNULL)
    raw = subprocess.check_output([binary, "resolve", dest/"deploy.json"])
    catalog = root/"catalog.json"
    catalog.write_bytes(raw)
    plan, = json.loads(raw)["plans"]
    worker = subprocess.Popen(["target/release/examples/stream_input", catalog, plan["id"], "--reuse"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def generate():
        job = dict(id="sample", model=args.model.name, task="diffuse", input=dict(steps=8, noise=noise))
        print(json.dumps(job), file=worker.stdin, flush=True)
        return json.loads(worker.stdout.readline())["ok"]["rgb"]

    return generate, worker


def external(args, noise):
    import torch
    import diffusers
    unet = diffusers.UNet2DModel.from_pretrained(args.model, local_files_only=True).cuda().eval()
    scheduler = diffusers.DDIMScheduler.from_pretrained(args.model, local_files_only=True)

    @torch.inference_mode()
    def generate():
        x = torch.tensor(noise, device="cuda", dtype=torch.float32).view(1, 3, 32, 32)
        scheduler.set_timesteps(8)
        for t in scheduler.timesteps:
            x = scheduler.step(unet(x, t).sample, t, x, eta=0).prev_sample
        return ((x/2+.5).clamp(0, 1)*255).round().int().permute(0, 2, 3, 1).flatten().tolist()

    return generate, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=["native", "diffusers"])
    parser.add_argument("archive", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    rng = random.Random(42)
    noise = [rng.gauss(0, 1) for _ in range(3072)]
    with TemporaryDirectory() as tmp:
        start = perf_counter()
        call, proc = (native(args, Path(tmp), noise) if args.engine == "native"
                      else external(args, noise))
        try:
            rgb = call()
            first = perf_counter()-start
            times = []
            for _ in range(5):
                before = perf_counter()
                output = call()
                times.append((perf_counter()-before)*1000)
                if output != rgb or len(output) != 3072:
                    raise ValueError("inconsistent image")
        finally:
            if proc:
                proc.stdin.close()
                if proc.wait(timeout=30):
                    raise RuntimeError("native worker failed")
        print(json.dumps(dict(engine=args.engine, first_s=first, warm_ms=times,
                              median_ms=median(times), rgb=rgb)))


if __name__ == "__main__":
    main()
