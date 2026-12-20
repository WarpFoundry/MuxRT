"""Check per-seed FP32 iteration states across interleaved denoising requests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

from builders.graph.batch import inspect_denoiser
from .denoise_batch import jobs, outputs
from .denoise_latents import instrument


def read_states(data, steps):
    size = 3072 * 4
    stride = 16 + size
    if len(data) != stride * sum(steps):
        raise ValueError("incomplete or extra state records")
    states = [[] for _ in steps]
    for offset in range(0, len(data), stride):
        seed, pos = struct.unpack_from("<QQ", data, offset)
        i = seed - 42
        if not 0 <= i < len(steps) or pos != len(states[i]) or pos >= steps[i]:
            raise ValueError("unexpected seed or iteration")
        states[i].append(hashlib.sha256(data[offset+16:offset+stride]).hexdigest())
    return states


def run(host, deployment, scratch, package, trace, steps):
    width, info = inspect_denoiser(deployment)
    shutil.copytree(deployment/"package", scratch/"package")
    shutil.copy2(package/"worker", scratch/"package/worker")
    shutil.copy2(deployment/"deploy.json", scratch/"deploy.json")
    model = json.loads((scratch/"package/muxrt_model.json").read_bytes())["model"]
    trace.unlink(missing_ok=True)
    env = dict(os.environ, MUXRT_CACHE=str(scratch/"cache"), MUXRT_MEASURE_WORKER_STEPS="1",
               MUXRT_POLICY="round-robin")
    raw = subprocess.check_output([host, "run", scratch/"deploy.json"], env=env,
                                  input=jobs(model, steps, trace=True), timeout=120)
    rows = list(map(json.loads, raw.splitlines()))
    peak = max(op.get("batch_requests", 0) for row in rows for step in row["trace"]
               for op in step["resources"]["operators"])
    if peak != (0 if width == 1 else width):
        raise ValueError("did not exercise requested width")
    return dict(width=width, weights_sha256=info["weights_sha256"],
                rgb_sha256=outputs(rows, len(steps), steps), states=read_states(trace.read_bytes(), steps))


def compare(host, pairs, root, builds):
    steps = [4, 3, 1, 2, 2, 3, 4, 1]
    results = [run(host, folder, root/str(i), *builds[source], steps)
               for i, (source, folder) in enumerate(pairs)]
    widths = [result.pop("width") for result in results]
    if widths[0] != 1 or max(widths) < 2 or any(row != results[0] for row in results[1:]):
        raise ValueError("missing serial control or inconsistent FP32 states")
    return dict(widths=widths, steps=steps, **results[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("--pair", nargs=2, type=Path, metavar=("SOURCE", "DEPLOYMENT"),
                        action="append", required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        builds = {}
        for source, _ in args.pair:
            if source not in builds:
                builds[source] = instrument(source, root/f"build{len(builds)}", keyed=True)
        print(json.dumps(compare(args.host, args.pair, root, builds), indent=2))
