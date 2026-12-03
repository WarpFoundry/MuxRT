"""Qualify complete image denoising and interleaved diffusion sessions on one fixed GPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from tests.integration.service import ROOT, call
from tests.runtime.package_checkpoints import serve


def stage(root, checkpoint, provider):
    folder = root / "checkpoint"
    folder.mkdir(parents=True)
    files = ["runner.py"]
    shutil.copyfile(Path(__file__).with_name("runner.py"), root / "runner.py")
    for name in ("config.json", "scheduler_config.json", "diffusion_pytorch_model.safetensors"):
        os.link(checkpoint / name, folder / name)
        files.append("checkpoint/" + name)
    contract = dict(name="image.noise-prediction", version=1, attributes=dict(dtype="float32", layout="NCHW"))
    target = dict(resident_mib={"$device": 1536, "cpu:0": 2048}, work_mib={"$device": 128},
                  session_mib={"$device": 2}, max_sessions=2)
    if provider:
        target["stage_composition"] = dict(
            stages={"denoise": {"forward": dict(requires=contract, provider=provider)}},
            providers={provider: dict(offers=contract, devices=["cuda"])})
    manifest = dict(abi=1, model="image-denoiser", tasks=["sample"], entrypoint="runner:load",
                    files=files, targets={"cuda": target})
    (root / "muxrt_model.json").write_text(json.dumps(manifest))


def trial(root, args, provider, reference, env):
    pkg = root / "release"
    stage(pkg, args.checkpoint, provider)
    deployment = root / "deployment.json"
    deployment.write_text(json.dumps(dict(models=[dict(path=str(pkg), outside_pool_mib=384, max_sessions=2)])))
    cfg = json.loads(subprocess.check_output([sys.executable, ROOT / "tools/catalog.py",
                                              "--deployment", deployment], env=env))
    with serve(root, cfg, env, binary=args.binary) as sock:
        def sample(case, job_id):
            start = perf_counter()
            request = dict(model="image-denoiser", task="sample", id=job_id, trace=True,
                           input=dict(steps=case["steps"], seed=case["seed"]))
            reply = call(sock, request)
            ms = (perf_counter() - start) * 1000
            assert reply.get("ok") == {"image_sha256": case["image_sha256"]}, reply
            trace = reply["trace"]
            assert len(trace) == case["steps"] and all(t["phase"] == "denoise" for t in trace)
            return dict(seed=case["seed"], steps=case["steps"], ms=ms, sha256=reply["ok"]["image_sha256"],
                        dispatch_us=[[t["dispatch_us"], t["finish_us"]] for t in trace])

        sample(reference[0], "warm")
        single = [sample(case, str(i)) for i, case in enumerate(reference)]
        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(sample, case, f"mixed-{i}") for i, case in enumerate(reference[:2])]
            overlapping = [job.result() for job in jobs]
        spans = [r["dispatch_us"] for r in overlapping]
        assert max(t[0][0] for t in spans) < min(t[-1][1] for t in spans)
        instance, = call(sock, {"instances": True})["instances"].values()
        receipt = instance["load_report"]
        bindings = receipt.get("stage_bindings")
        assert bindings == ({"denoise": {"forward": provider}} if provider else None)
        return dict(solo=single, overlapping=overlapping, bindings=bindings, fixed=receipt["fixed_memory"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "worker", "binary", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.binary = args.binary.resolve()
    args.checkpoint = args.checkpoint.resolve()
    env = dict(os.environ, MUXRT_MODEL_PYTHON=str(args.worker.resolve()), MUXRT_POLICY="round-robin",
               MUXRT_CATALOG_TOOL=str(ROOT / "tools/catalog.py"), OMP_NUM_THREADS="4", HF_HUB_OFFLINE="1")
    cases = [(7, 12), (19, 8), (83, 1), (223, 50), (193, 12), (309, 12)]
    direct = json.loads(subprocess.check_output(
        [args.worker, Path(__file__).with_name("direct.py"), args.checkpoint, json.dumps(cases)], env=env))
    reference = direct["samples"]
    arms = []
    for provider in (None, "cuda.eager", "cuda.graph", "cuda.graph", "cuda.eager", None):
        with TemporaryDirectory(dir=args.checkpoint.parent) as temp:
            root = Path(temp)
            arm = trial(root, args, provider, reference, dict(env, MUXRT_CACHE=str(root / "cache")))
            arms.append(arm)
            assert arm["fixed"]["reserved_mib"] == arms[0]["fixed"]["reserved_mib"]
    evidence = dict(direct=direct, service_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest(), arms=arms)
    args.output.write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
