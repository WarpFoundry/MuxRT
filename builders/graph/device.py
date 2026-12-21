"""Read the same single-device inventory as the native MuxRT host."""
import json
from pathlib import Path
import re
import subprocess


class CudaDevice:
    def __init__(self, host):
        self.probe = Path(host).resolve(strict=True).with_name("muxrt-cuda-probe")
        rows = self._read("inventory")
        if len(rows) != 1:
            raise ValueError("expected one local NVIDIA GPU")
        self.queue, info = next(iter(rows.items()))
        if not re.fullmatch(r"cuda:GPU-[a-zA-Z0-9-]+", self.queue) or not isinstance(info, dict):
            raise ValueError("invalid CUDA inventory")
        self.uuid = self.queue.split(":", 1)[1]
        props = self._read("fingerprint", self.uuid)
        arch = props.get("arch")
        name, driver = props.get("device"), props.get("driver")
        if (props.get("vendor") != "nvidia" or not isinstance(arch, str)
                or not re.fullmatch(r"sm_[1-9][0-9]+", arch)
                or any(not isinstance(s, str) or not s.strip() for s in (name, driver))
                or arch != info.get("arch") or driver != info.get("driver")
                or type(info.get("capacity")) is not int or info["capacity"] < 1):
            raise ValueError("invalid or inconsistent CUDA fingerprint")
        # Preserve the v1 policy wire format for existing offline measurements.
        self.label = f"{name}, {driver}"
        self.hardware = f"{self.label}, {arch[3:-1]}.{arch[-1]}"

    def _read(self, *args):
        try:
            data = json.loads(subprocess.check_output([self.probe, *args], timeout=5))
        except (OSError, subprocess.SubprocessError) as error:
            raise ValueError(f"cannot run {self.probe.name} {args[0]} beside the host") from error
        if not isinstance(data, dict):
            raise ValueError("expected a CUDA probe object")
        return data

    def processes(self):
        rows = self._read("usage", self.uuid)
        if any(not re.fullmatch(r"[1-9][0-9]*", pid) or type(mib) is not int or mib < 0
               for pid, mib in rows.items()):
            raise ValueError("invalid CUDA process sample")
        return {int(pid): mib for pid, mib in rows.items()}


def hardware(host):
    return CudaDevice(host).hardware
