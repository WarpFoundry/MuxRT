"""Single-device NVML identity and process group memory accounting."""
import ctypes as ct
from hashlib import sha256
import os


class Process(ct.Structure):
    _fields_ = [("pid", ct.c_uint), ("bytes", ct.c_ulonglong),
                ("gpu_instance", ct.c_uint), ("compute_instance", ct.c_uint)]


def checked(code):
    if code:
        raise RuntimeError(f"NVML error {code}")


class Monitor:
    def __init__(self):
        self.nv = ct.CDLL("libnvidia-ml.so.1")
        checked(self.nv.nvmlInit_v2())
        count = ct.c_uint()
        checked(self.nv.nvmlDeviceGetCount_v2(ct.byref(count)))
        if count.value != 1:
            raise ValueError("paired qualification requires one physical GPU")
        self.handle = ct.c_void_p()
        checked(self.nv.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(self.handle)))

    def identity(self):
        def field(function, *args):
            value = ct.create_string_buffer(128)
            checked(function(*args, value, ct.sizeof(value)))
            return value.value.decode()

        name = field(self.nv.nvmlDeviceGetName, self.handle)
        driver = field(self.nv.nvmlSystemGetDriverVersion)
        uuid = field(self.nv.nvmlDeviceGetUUID, self.handle)
        return dict(gpu=f"{name}, {driver}", device_sha256=sha256(f"cuda:{uuid}".encode()).hexdigest())

    def sample(self, pgid):
        rows = (Process * 128)()
        count = ct.c_uint(len(rows))
        checked(self.nv.nvmlDeviceGetComputeRunningProcesses_v3(
            self.handle, ct.byref(count), rows))
        total = 0
        for proc in rows[:count.value]:
            try:
                if os.getpgid(proc.pid) == pgid:
                    total += proc.bytes
            except ProcessLookupError:
                pass
        return total
