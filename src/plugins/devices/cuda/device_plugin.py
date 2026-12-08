"""Discover independent CUDA queues and their physical VRAM domains."""

import csv
import json
import sys
from pathlib import Path
import shutil
import subprocess

PLUGIN_ID = "cuda"
DEVICE_ABI = 1


def prepare_fixed_pool(domain, peak_mib, outside_pool_mib):
    from plugins.devices.cuda.fixed_pool import FixedPool
    return FixedPool(domain, peak_mib, outside_pool_mib)


def profile_memory(domain, reset):
    from plugins.devices.cuda.profile_memory import snapshot
    return snapshot(domain, reset)


def gpu_rows(fields):
    completed = subprocess.run(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    )
    return csv.reader(completed.stdout.splitlines(), skipinitialspace=True)


def probe():
    domains, compute = {}, {}
    if shutil.which("nvidia-smi"):
        for uuid, used, free, cc, version in gpu_rows(
            "uuid,memory.used,memory.free,compute_cap,driver_version"
        ):
            key = "cuda:" + uuid.strip()
            # Exclude driver-reserved memory while retaining capacity used by other clients.
            domains[key] = int(used) + int(free)
            compute[key] = dict(
                ready=True, device_class="gpu",
                worker_env={"CUDA_VISIBLE_DEVICES": uuid.strip()},
                memory_domains=[key, "cpu:0"],
                pool_domain=key,
                features=[
                    "cuda",
                    "sm_" + cc.strip().replace(".", ""),
                    "driver_" + version.strip(),
                ],
            )
    return dict(
        domains=domains,
        compute=compute,
        compute_probe={"program": sys.executable, "args": [str(Path(__file__).resolve()), "--queues"]},
        memory_probe={
            "program": sys.executable,
            "args": [str(Path(__file__).resolve())],
        },
    )


def bind_package(queue, target, release):
    options = target["provider_options"]
    if "native_worker" in target or set(options) != {"checkpoint_weights"}:
        raise ValueError("expected Python CUDA checkpoint_weights provider options")
    policy = options["checkpoint_weights"]
    if set(policy) != {"cache_mib", "stream_mib"}:
        raise ValueError("checkpoint_weights requires cache_mib and stream_mib")
    cache, window = policy["cache_mib"], policy["stream_mib"]
    from plugins.devices.cuda.checkpoint_weights import check_weight_budgets
    check_weight_budgets(target, queue["id"], cache, window)
    return None, None, dict(package_context=str(Path(__file__).with_name("weight_context.py")),
                            weight_cache_mib=cache, weight_stream_mib=window)


if __name__ == "__main__":
    if "--queues" in sys.argv:
        print(json.dumps({"cuda:" + uuid.strip(): {"ready": True} for (uuid,) in gpu_rows("uuid")}))
        sys.exit(0)
    print(
        json.dumps(
            {
                "cuda:" + uuid.strip(): int(free)
                for uuid, free in gpu_rows("uuid,memory.free")
            }
        )
    )
