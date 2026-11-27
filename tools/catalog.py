"""Build a local deployment catalog from actual device headroom and explicit model roots."""

import argparse
import csv
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plugins"))
from runtime.extension import load_module


def devices():
    with open("/proc/meminfo") as f:
        memory = next(
            int(l.split()[1]) // 1024 for l in f if l.startswith("MemAvailable:")
        )
    result = {"cpu:0": memory}
    if shutil.which("nvidia-smi"):
        cmd = [
            "nvidia-smi",
            "--query-gpu=uuid,memory.free",
            "--format=csv,noheader,nounits",
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode == 0:
            result.update(
                {
                    "cuda:" + uuid.strip(): int(mib.strip())
                    for uuid, mib in csv.reader(p.stdout.splitlines())
                }
            )
    return result


def build(args):
    capacity = devices()
    features = {"cpu:0": [platform.machine(), "cpu"]}
    if len(capacity) > 1:
        probe = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=uuid,compute_cap,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
        )
        for id, cc, driver in (
            csv.reader(probe.stdout.splitlines()) if probe.returncode == 0 else []
        ):
            features["cuda:" + id.strip()] = [
                "cuda",
                "sm_" + cc.strip().replace(".", ""),
                "driver_" + driver.strip(),
            ]
    gpu_only = getattr(args, "gpu_only", False)
    if gpu_only and not any(d.startswith("cuda:") for d in capacity):
        raise ValueError("--gpu-only requires a detected CUDA GPU")
    builtins = ROOT / "tools/catalog_adapters"
    paths = [*getattr(args, "catalog_adapter", []), builtins / "small_gpu.py", builtins / "qwen.py"]
    adapters = [load_module(path).describe for path in paths]
    plans, plugins = [], {}
    for folder in args.models:
        for describe in adapters:
            matched = describe(folder.resolve(), args, capacity, features, ROOT)
            if matched is None:
                continue
            workers, candidates = matched
            if gpu_only:
                candidates = [p for p in candidates if all(dev.startswith("cuda:") for dev in p["compute"])]
            if not candidates:
                raise ValueError(f"no eligible deployment for {folder}")
            if getattr(args,"variant",None) and not all(p["options"].get("variant") for p in candidates):
                raise ValueError(f"adapter did not resolve the selected variant for {folder}")
            for name, worker in workers.items():
                if name in plugins and plugins[name] != worker:
                    raise ValueError(f"conflicting worker definition {name}")
                plugins[name] = worker
            plans.extend(candidates)
            break
        else:
            raise ValueError(f"no catalog adapter recognized {folder}")
    plans.sort(key=lambda p: p["compute"][0].startswith("cpu"))
    return dict(
        version=1,
        live_probe=True,
        devices=capacity,
        features=features,
        plugins=plugins,
        plans=plans,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--catalog-adapter", action="append", type=Path, default=[], help="trusted external architecture descriptor")
    p.add_argument("--bases", type=Path)
    p.add_argument("--variant",type=Path,help="apply a local weight variant to the selected model")
    p.add_argument(
        "--chat-template",
        type=Path,
        help="optional deployment template, applied to messages and tools by the model tokenizer",
    )
    p.add_argument("--context", type=int, default=512)
    placement = p.add_mutually_exclusive_group()
    placement.add_argument("--gpu-only", action="store_true", help="emit only CUDA compute plans; retain host memory accounting")
    placement.add_argument(
        "--gpu-layers", type=int, help="add a mixed plan with the final N layers on GPU"
    )
    p.add_argument("--kv-page-tokens", type=int, choices=(8, 16, 32, 64), help="enable paged CUDA full attention")
    p.add_argument("--kv-format", choices=["native","int8-token-head"],default="native")
    p.add_argument("--kv-pool-mib", type=int, default=32, help="per-instance physical KV page budget")
    p.add_argument("--kv-initial-mib", type=int, help="initial single-GPU KV quota; later steps request additional MiB")
    p.add_argument("--prefix-cache-mib", type=int, default=0, help="cap retained hybrid prefix snapshots")
    p.add_argument("--prefix-share-scope", help="trusted deployment group allowed to share this instance")
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument(
        "--decode-batch",
        type=int,
        default=1,
        help="max simultaneous greedy decode rows; reserve work memory for the batch",
    )
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    if a.variant and len(a.models) != 1:
        p.error("--variant selects one model root")
    print(json.dumps(build(a), ensure_ascii=False, indent=2))
