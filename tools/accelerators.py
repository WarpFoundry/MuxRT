"""Inventory Linux accelerator nodes without claiming executable plans or device memory capacity."""

import errno
import json
import os
from pathlib import Path


def inventory():
    devices = []
    for entry in sorted(Path("/sys/class/accel").glob("accel[0-9]*")):
        bus = (entry / "device").resolve()
        driver = bus / "driver"
        node = Path("/dev/accel") / entry.name
        row = dict(
            node=str(node),
            pci=bus.name,
            driver=driver.resolve().name if driver.exists() else None,
        )
        for field in (
            "vendor",
            "device",
            "npu_busy_time_us",
            "npu_memory_utilization",
            "npu_current_frequency_mhz",
            "npu_max_frequency_mhz",
        ):
            if (bus / field).is_file():
                try:
                    row[field] = (bus / field).read_text().strip()
                except OSError:
                    pass
        try:
            fd = os.open(node, os.O_RDWR | os.O_CLOEXEC)
            os.close(fd)
            row["open"] = "ok"
        except OSError as e:
            row["open"] = errno.errorcode.get(e.errno, str(e.errno))
        devices.append(row)
    return devices


if __name__ == "__main__":
    print(json.dumps(inventory(), indent=2))
