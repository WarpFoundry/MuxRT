"""Linux host compute and physical system memory."""

import json
import platform
import sys
from pathlib import Path

PLUGIN_ID = "linux-host"
DEVICE_ABI = 1


def available_memory():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return {"cpu:0": int(line.split()[1]) // 1024}
    raise RuntimeError("MemAvailable missing from /proc/meminfo")


def probe():
    return {
        "domains": available_memory(),
        "memory_probe": {
            "program": sys.executable,
            "args": [str(Path(__file__).resolve())],
        },
        "compute": {
            "cpu:0": {
                "ready": True,
                "memory_domains": ["cpu:0"],
                "features": ["cpu", platform.machine()],
            }
        },
    }


if __name__ == "__main__":
    print(json.dumps(available_memory()))
