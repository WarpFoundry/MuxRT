"""Time ready sessions with large original inputs while a second GPU model handles foreground work."""

import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tests.scheduler.device_headroom import catalog
from tests.integration.four_gpu_tasks import EVIDENCE
from tests.integration.live_mixture import percentile95
from tests.runtime.package_checkpoints import serve
from tests.integration.service import ROOT, call

STEPS = 80
ELEMENTS = 262144
ENTRY = """
from . import sampler
import torch

sampler.ALPHAS = tuple(0.25 + 0.75*i/STEPS for i in range(STEPS+1))

class Model(sampler.Sampler):
    def open(self, task, data):
        values = torch.tensor(data, device=self.weights.device, dtype=torch.float32)
        means = values.reshape(-1, 2).mean(0) / 128
        return sampler.State(means.tolist(), guided=True)

    def step(self, state):
        if state.guided and not state.index:
            return {"phase":"conditioned", "input_boundary":{"update":True}}
        return super().step(state)

def load_model(context):
    return Model(sampler.read_weights(context["root"] / "weights.bin"))
"""


def package(folder):
    source = ROOT / "products/muxrt/examples/latent_denoiser"
    folder.mkdir()
    shutil.copyfile(source / "muxrt_model.py", folder / "sampler.py")
    shutil.copyfile(source / "weights.bin", folder / "weights.bin")
    spec = {
        "abi": 1,
        "model": "conditioned-ddim",
        "tasks": ["denoise-grid-mean"],
        "files": ["weights.bin", "sampler.py"],
        "targets": {
            "cuda": {
                "resident_mib": {"$device": 384, "cpu:0": 768},
                "session_mib": {"$device": 2},
                "work_mib": {"$device": 32},
                "step_batch": {"denoise-grid-mean": 4},
            }
        },
    }
    (folder / "muxrt_model.py").write_text(
        f"MUXRT_MODEL = {spec!r}\nSTEPS = {STEPS}\n" + ENTRY
    )


def reference(data):
    x = [sum(data[j::2]) / (len(data) // 2) / 128 for j in (0, 1)]
    weights = [
        [v / 8 for v in row] for row in ((2, -1, 1, 0, 3, -3), (-2, 3, 0, 1, 1, 2))
    ]
    for i in range(STEPS):
        alpha, following = (0.25 + 0.75 * k / STEPS for k in (i, i + 1))
        hidden = [
            math.tanh(w[0] * x[0] + w[1] * x[1] + w[2] * (1 - alpha) + w[3])
            for w in weights
        ]
        noise = [sum(h * w[j] for h, w in zip(hidden, weights)) for j in (4, 5)]
        x = [
            math.sqrt(following / alpha) * (v - math.sqrt(1 - alpha) * n)
            + math.sqrt(1 - following) * n
            for v, n in zip(x, noise)
        ]
    return x


def run(folder, engine, cfg, inputs, expected):
    text = json.loads((EVIDENCE / "reference.json").read_text())["embedding"]["text"]
    embed = {
        "task": "embedding",
        "model": "bge-small-zh-v1.5",
        "priority": 8,
        "input": {"texts": text},
    }
    ids = [f"background-{i}" for i in range(len(inputs))]
    with serve(
        folder, cfg, dict(os.environ, MUXRT_CACHE=str(folder / "cache")), binary=engine
    ) as sock:
        control = call(sock, dict(embed, id="control"))["ok"]
        for ident, values in zip(ids, inputs):
            job = {
                "id": ident,
                "task": "denoise-grid-mean",
                "input": values,
                "trace": True,
            }
            assert call(sock, job)["partial"] is True
        chunk = {"sequence": 0, "end": True, "data": {"offset": [0, 0]}}

        def submit(job):
            row = call(sock, job)
            return row, (time.perf_counter() - start) * 1000

        with ThreadPoolExecutor(20) as clients:
            start = time.perf_counter()
            background = [
                clients.submit(submit, {"append_input": i, "chunk": chunk}) for i in ids
            ]
            foreground = []
            for index in range(16):
                at = index * 20 + 10
                time.sleep(max(0.0, start + at / 1000 - time.perf_counter()))
                foreground.append(
                    (at, clients.submit(submit, dict(embed, id=f"front-{index}")))
                )
            results = [future.result() for future in background]
            latency = []
            for at, future in foreground:
                row, finish = future.result()
                assert row["ok"] == control
                latency.append(finish - at)
        largest = max(
            step["batch_width"] for row, _ in results for step in row["trace"]
        )
        assert largest > 1
        error = max(
            abs(a - b)
            for (row, _), control_xy in zip(results, expected, strict=True)
            for a, b in zip(row["ok"]["latent"], control_xy, strict=True)
        )
        assert error < 2e-5, error
        assert all(
            sum(s["phase"] == "denoise" for s in row["trace"]) == STEPS
            for row, _ in results
        )
        owners = call(sock, {"resources": True})["owners"]
        assert all(not row.get("request") for row in owners)
    return {
        "engine_sha256": hashlib.sha256(engine.read_bytes()).hexdigest(),
        "background_ms": max(t for _, t in results),
        "foreground_offered_p95_ms": percentile95(latency),
        "foreground_offered_ms": latency,
        "largest_batch": largest,
        "max_error": error,
        "latent": [r["ok"]["latent"] for r, _ in results],
        "background_steps": STEPS * len(results),
        "foreground_matched": 16,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("embedding", "python", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--baseline-engine", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        package(folder / "model")
        cfg = catalog(
            folder / "model",
            args.embedding.resolve(),
            "--gpu-only",
            "--python",
            args.python.resolve(),
        )
        inputs = [[i % (100 + 10 * j) for i in range(ELEMENTS)] for j in range(4)]
        expected = [reference(x) for x in inputs]
        report = {
            "elements_per_request": ELEMENTS,
            "steps_per_request": STEPS,
            "expected": expected,
        }
        if args.baseline_engine:
            report["before"] = run(
                folder, args.baseline_engine.resolve(), cfg, inputs, expected
            )
        report["after"] = run(
            folder, ROOT / "target/release/muxrt", cfg, inputs, expected
        )
        if "before" in report:
            assert report["before"]["latent"] == report["after"]["latent"]
    args.output.write_text(json.dumps(report, indent=2) + "\n")
