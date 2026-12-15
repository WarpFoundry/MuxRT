"""Validate native RGB and intermediate latents against the pinned reference."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image


def digest(data):
    return hashlib.sha256(data).hexdigest()


def scores(rgb, reference):
    # 11x11 Gaussian window, sigma 1.5, valid region, population covariance.
    w = np.exp(-np.arange(-5, 6, dtype=float)**2 / 4.5)
    w /= w.sum()

    def avg(x):
        for axis in (0, 1):
            windows = np.lib.stride_tricks.sliding_window_view(x, 11, axis=axis)
            x = np.einsum("...i,i->...", windows, w)
        return x

    x = np.asarray(rgb, dtype=float) / 255
    y = np.asarray(reference, dtype=float) / 255
    mx, my = avg(x), avg(y)
    luminance = (2*mx*my + .01**2) / (mx**2 + my**2 + .01**2)
    contrast = (2*(avg(x*y)-mx*my) + .03**2) / (
        avg(x*x)-mx*mx + avg(y*y)-my*my + .03**2)
    mse = np.mean((x-y)**2)
    return dict(psnr_db=float(-10*np.log10(max(mse, 1e-30))),
                ssim=float(np.mean(luminance*contrast)))


def service(binary, model, prompts, inputs, cooperative):
    with tempfile.TemporaryDirectory() as tmp:
        deploy = Path(tmp) / "sd"
        subprocess.run([binary, "import", model, deploy], check=True, stdout=subprocess.DEVNULL)
        jobs = [dict(id=str(i), trace=True, model=model.name, task="text-to-image",
                     input=dict(prompt=p, steps=20, guidance=7.5, noise=x.flatten().tolist()))
                for i, (p, x) in enumerate(zip(prompts, inputs))]
        if cooperative:
            for job in jobs:
                job["input"]["cooperative"] = True
        results = subprocess.check_output([binary, "run", deploy/"deploy.json"], text=True,
                                          input="".join(json.dumps(j)+"\n" for j in jobs))
        return {int(row["id"]): row for row in map(json.loads, results.splitlines())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--probe", type=Path)
    p.add_argument("--muxrt", type=Path)
    p.add_argument("--cooperative", action="store_true")
    args = p.parse_args()
    if args.cooperative and not args.muxrt:
        p.error("cooperative checks require the installed worker")
    if not (args.probe or args.muxrt):
        p.error("supply --probe or --muxrt")
    args.out.mkdir(exist_ok=True, parents=True)
    pinned = Path(__file__).resolve().parents[2] / "evidence/sd15/fixtures.json"
    cases = json.loads(pinned.read_text())["cases"]
    prompts = [c["prompt"] for c in cases]
    for c in cases:
        for name, sha in c["sha256"].items():
            if digest((args.reference/name).read_bytes()) != sha:
                raise ValueError(f"fixture changed: {name}")
    inputs = [np.load(args.reference/f"{i}-initial.npy") for i in range(len(cases))]
    if args.probe:
        import io
        data = subprocess.check_output([args.probe, args.model, *prompts],
                                       input=b"".join(x.tobytes() for x in inputs))
        stream = io.BytesIO(data)
    if args.muxrt:
        responses = service(args.muxrt, args.model, prompts, inputs, args.cooperative)
    report = []
    for i, c in enumerate(cases):
        ref = Image.open(args.reference/f"{i}.png").convert("RGB")
        if digest(ref.tobytes()) != c["rgb_sha256"]:
            raise ValueError("reference pixels changed")
        row = dict(prompt=c["prompt"])
        if args.probe:
            for step in (1, 20):
                x = np.frombuffer(stream.read(32768), "<f2").reshape(4096, 4).astype(float)
                y = np.load(args.reference/f"{i}-step{step}.npy").reshape(4, 4096).T
                row[f"step{step}_mae"] = float(np.abs(x-y).mean())
            raw = stream.read(512*512*3)
        if args.muxrt:
            reply = responses[i]
            output = reply["ok"]
            pixels = bytes(output["rgb"])
            if args.probe and pixels != raw:
                raise ValueError("service and probe disagree")
            raw = pixels
            row["phases"] = [s["phase"] for s in reply["trace"]]
            update = ["unet_block"]*20 if args.cooperative else []
            decoder = ["vae_block"]*13 if args.cooperative else []
            expected = ["condition"] + (update+["denoise"])*20 + decoder + ["decode_image"]
            if row["phases"] != expected:
                raise ValueError("wrong scheduler phases")
        image = Image.frombytes("RGB", (512, 512), raw)
        image.save(args.out/f"{i}.png")
        row.update(rgb_sha256=digest(raw), **scores(image, ref))
        report.append(row)
    print(json.dumps(report, indent=2))
    if not all(r["psnr_db"] >= 20 and r["ssim"] >= .85 for r in report):
        raise SystemExit("SD 1.5 quality gate failed")


if __name__ == "__main__":
    main()
