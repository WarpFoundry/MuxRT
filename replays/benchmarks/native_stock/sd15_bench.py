"""Run the registered batch-one SD 1.5 comparison with verified RGB output."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from paired import measure, native_session, request, run_pair_series


def child(engine, binary, model, initial, dest, prompt, expected):
    import numpy as np
    noise = np.load(initial)
    with TemporaryDirectory() as d:
        worker = None
        if engine == "native":
            data = dict(prompt=prompt, steps=20, guidance=7.5, noise=noise.flatten().tolist())
            worker = native_session(binary, model, Path(d))

            def generate():
                return bytes(request(worker, model, "text-to-image", data)["rgb"])
        else:
            from sd15_reference import pipeline, torch
            pipe = pipeline(model)

            @torch.inference_mode()
            def generate():
                return pipe(prompt=prompt, negative_prompt="", height=512, width=512,
                            num_inference_steps=20, guidance_scale=7.5, eta=0.,
                            latents=torch.from_numpy(noise).cuda()).images[0].tobytes()
        try:
            record, rgb = measure(generate)
            record["rgb_sha256"] = sha256(rgb).hexdigest()
            if record["rgb_sha256"] != expected:
                raise ValueError("output changed from quality probe")
            if len(rgb) != 512*512*3:
                raise ValueError("missing RGB bytes")
            dest.write_text(json.dumps(record))
        finally:
            if worker:
                worker.stdin.close()
                if worker.wait(timeout=30):
                    raise RuntimeError("native execution failed")


if __name__ == "__main__":
    model, binary, folder, results = map(Path, sys.argv[1:5])
    initial = folder/"0-initial.npy"
    evidence = Path(__file__).resolve().parents[2]/"evidence/sd15"
    fixtures = json.loads((evidence/"fixtures.json").read_text())
    case = fixtures["cases"][0]
    prompt = case["prompt"]
    if len(sys.argv) == 7:
        engine = sys.argv[5]
        native = json.loads((evidence/"quality.json").read_text())[0]
        expected = native if engine == "native" else case
        child(engine, binary, model, initial, Path(sys.argv[6]), prompt, expected["rgb_sha256"])
    else:
        from importlib.metadata import version
        digest = sha256(initial.read_bytes()).hexdigest()
        if digest != case["sha256"][initial.name]:
            raise ValueError("input differs from the pinned fixture")
        run_pair_series("diffusers", results,
                        lambda e, path: [sys.executable, *sys.argv, e, path],
                        dict(prompt=prompt, initial_sha256=digest, steps=20, guidance=7.5,
                             precision="FP16", revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
                             diffusers=version("diffusers"), torch=version("torch"),
                             binary_sha256=sha256(binary.read_bytes()).hexdigest(),
                             plugin_sha256=sha256((binary.resolve().parents[1]/"plugins/sd15/worker").read_bytes()).hexdigest()))
