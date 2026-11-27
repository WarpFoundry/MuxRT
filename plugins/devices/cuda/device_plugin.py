"""Discover independent CUDA queues and their physical VRAM domains."""

import csv
import json
import sys
from pathlib import Path
import shutil
import subprocess

PLUGIN_ID = "cuda"
DEVICE_ABI = 1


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
        for uuid, free, cc, version in gpu_rows(
            "uuid,memory.free,compute_cap,driver_version"
        ):
            key = "cuda:" + uuid.strip()
            domains[key] = int(free)
            compute[key] = dict(
                ready=True,
                worker_env={"CUDA_VISIBLE_DEVICES": uuid.strip()},
                memory_domains=[key, "cpu:0"],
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
