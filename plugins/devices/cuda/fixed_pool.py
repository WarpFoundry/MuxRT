"""One private, pre-backed CUDA async pool per fixed worker (visible device zero)."""

import csv
import os
import subprocess


def checked(reply):
    error, *values = reply
    if error:
        raise RuntimeError(f"CUDA memory pool operation failed: {error}")
    return values[0] if values else None


def process_mib(uuid):
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            uuid,
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5,
    )
    for pid, size in csv.reader(rows.splitlines()):
        if int(pid) == os.getpid():
            return int(size)
    raise RuntimeError("GPU driver did not report the initialized worker context")


class FixedPool:
    def __init__(self, domain, peak, outside):
        os.environ["CUDA_VISIBLE_DEVICES"] = domain.split(":", 1)[1]
        import torch
        from cuda.bindings import driver, runtime

        self.rt = runtime
        self.uuid = os.environ["CUDA_VISIBLE_DEVICES"]
        self.peak = peak
        torch.cuda.init()
        torch.cuda.synchronize()
        device = (
            str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
        )
        if (
            device != self.uuid.lower().removeprefix("gpu-")
            or torch.cuda.get_allocator_backend() != "cudaMallocAsync"
        ):
            raise RuntimeError(
                "fixed pool requires the selected GPU and cudaMallocAsync before model loading"
            )
        # The CUDA driver charges memory in allocation granules. Round down and verify the actual grant.
        mib = (peak - process_mib(self.uuid) - outside) // 32 * 32
        if mib <= 0:
            raise ValueError(
                f"fixed peak {peak} MiB cannot cover initialized CUDA context and outside-pool headroom {outside} MiB"
            )
        props = runtime.cudaMemPoolProps()
        props.allocType = runtime.cudaMemAllocationType.cudaMemAllocationTypePinned
        props.location.type = runtime.cudaMemLocationType.cudaMemLocationTypeDevice
        props.location.id = 0
        props.maxSize = mib << 20
        self.pool = checked(runtime.cudaMemPoolCreate(props))
        self.bytes = props.maxSize
        attr = runtime.cudaMemPoolAttr.cudaMemPoolAttrReleaseThreshold
        checked(
            runtime.cudaMemPoolSetAttribute(
                self.pool, attr, driver.cuuint64_t(self.bytes)
            )
        )
        checked(runtime.cudaDeviceSetMemPool(0, self.pool))
        # Force backing before ready. Releasing this allocation leaves reusable storage in our pool.
        block = torch.empty(self.bytes, dtype=torch.uint8, device="cuda")
        self.used_probe = self.attribute("cudaMemPoolAttrUsedMemCurrent")
        del block
        torch.cuda.synchronize()
        if self.used_probe < self.bytes:
            raise RuntimeError("worker allocator did not use its fixed CUDA pool")
        self.receipt()

    def attribute(self, name):
        attr = getattr(self.rt.cudaMemPoolAttr, name)
        return int(checked(self.rt.cudaMemPoolGetAttribute(self.pool, attr)))

    def oom(self, exc):
        import torch

        if (
            isinstance(exc, torch.OutOfMemoryError)
            or getattr(exc, "error_code", None) == 2
        ):
            return {
                "error_kind": "fixed_memory_exhausted",
                "error": f"{exc}; fixed {self.peak} MiB, pool {self.bytes} bytes, peak used {self.attribute('cudaMemPoolAttrUsedMemHigh')} bytes",
            }
        return {}

    def receipt(self):
        import torch

        torch.cuda.synchronize()
        backing = self.attribute("cudaMemPoolAttrReservedMemCurrent")
        driver_mib = process_mib(self.uuid)
        if backing < self.bytes or driver_mib > self.peak:
            raise RuntimeError(
                f"fixed CUDA peak {self.peak} MiB, pool backing {backing} of {self.bytes} bytes, driver usage {driver_mib} MiB"
            )
        return {
            "backend": "cuda-private-async",
            "backed_bytes": backing,
            "pool_limit_bytes": self.bytes,
            "used_bytes": self.attribute("cudaMemPoolAttrUsedMemCurrent"),
            "driver_mib": driver_mib,
            "peak_mib": self.peak,
        }
