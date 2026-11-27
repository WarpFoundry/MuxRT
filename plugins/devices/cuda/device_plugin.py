"""Discover independent CUDA queues and their physical VRAM domains."""
import csv
import shutil
import subprocess

PLUGIN_ID = "cuda"
DEVICE_ABI = 1


def probe():
    domains, compute = {}, {}
    if shutil.which("nvidia-smi"):
        completed = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.free,compute_cap,driver_version",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
        for uuid, free, cc, version in csv.reader(completed.stdout.splitlines(), skipinitialspace=True):
            key = "cuda:" + uuid.strip()
            domains[key] = int(free)
            compute[key] = dict(ready=True, worker_env={"CUDA_VISIBLE_DEVICES": uuid.strip()}, memory_domains=[key,"cpu:0"],
                                features=["cuda","sm_"+cc.strip().replace(".",""),"driver_"+version.strip()])
    return dict(domains=domains, compute=compute)
