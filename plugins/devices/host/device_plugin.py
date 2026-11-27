"""Linux host compute and physical system memory."""
from pathlib import Path
import platform

PLUGIN_ID = "linux-host"
DEVICE_ABI = 1


def probe():
    available = next(int(row.split()[1]) // 1024 for row in Path("/proc/meminfo").read_text().splitlines()
                     if row.startswith("MemAvailable:"))
    return dict(domains={"cpu:0": available}, compute={"cpu:0": dict(
        ready=True, memory_domains=["cpu:0"], features=["cpu", platform.machine()])})
