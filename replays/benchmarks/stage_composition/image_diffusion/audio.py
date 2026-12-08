"""Replay streaming ASR with 48 pretrained image samples on the same GPU."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import wave

from replays.benchmarks.stage_composition.diffusion_audio import trial
from replays.benchmarks.stage_composition.image_diffusion.replay import stage
from tests.harness.four_gpu_tasks import EVIDENCE, requests
from tests.harness.service import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "asr", "worker", "binary", "wav", "solo", "output"):
        parser.add_argument(key, type=Path)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--bounded-turn", action="store_true")
    variants.add_argument("--compare-to-graph", choices=("cuda.ddim-step", "cuda.ddim-time-table"))
    args = parser.parse_args()
    _, speech, _, _ = requests(args.wav, json.loads((EVIDENCE / "reference.json").read_text()))
    with wave.open(str(args.wav)) as wav:
        pcm = wav.readframes(wav.getnframes())
    baseline = json.loads(args.solo.read_text())["direct"]["samples"][0]
    job = dict(model="image-denoiser", task="sample",
               input=dict(steps=baseline["steps"], seed=baseline["seed"]))
    runs = []
    control, candidate = ("cuda.graph", args.compare_to_graph) if args.compare_to_graph else ("cuda.eager", "cuda.graph")
    if args.bounded_turn:
        control = candidate = "cuda.ddim-time-table"
    for index, provider in enumerate((control, candidate, candidate, control)):
        with TemporaryDirectory(dir=args.checkpoint.resolve().parent) as tmp:
            root = Path(tmp)
            pkg = root / "release"
            stage(pkg, args.checkpoint.resolve(), provider, bounded_turn=args.bounded_turn and index in (1, 2))
            env = dict(os.environ, MUXRT_MODEL_PYTHON=str(args.worker.resolve()), MUXRT_COOPERATIVE_YIELD="1",
                       MUXRT_CATALOG_TOOL=str(ROOT / "src/products/muxrt/tools/catalog.py"), OMP_NUM_THREADS="4",
                       MUXRT_CACHE=str(root / "cache"), HF_HUB_OFFLINE="1")
            deployment = root / "deployment.json"
            deployment.write_text(json.dumps(dict(models=[
                dict(path=str(pkg), outside_pool_mib=384, max_sessions=2),
                dict(path=str(args.asr.resolve()))])))
            cfg = json.loads(subprocess.check_output([sys.executable, ROOT / "src/products/muxrt/tools/catalog.py",
                "--deployment", deployment, "--step-slice-ms", "42"], env=env))
            run = trial(root, cfg, env, args.binary.resolve(), speech, pcm, True, denoising=job)
            assert run["latent"] == {"image_sha256": baseline["image_sha256"]}
            assert run["denoise_steps"] == 48 * baseline["steps"]
            runs.append(run)
            assert run["token_ids"] == runs[0]["token_ids"]
            assert sorted(run["fixed_grants"].values(), key=str) == sorted(runs[0]["fixed_grants"].values(), key=str)
    args.output.write_text(json.dumps(runs, indent=2) + "\n")


if __name__ == "__main__":
    main()
