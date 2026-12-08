"""Read process-local CUDA allocator peaks and the driver's current usage for this worker."""

import csv
import os
import subprocess


def snapshot(domain, reset):
    uuid = domain.removeprefix("cuda:")
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    import torch

    props = torch.cuda.get_device_properties(0)
    if (
        str(props.uuid).removeprefix("GPU-").lower()
        != uuid.removeprefix("GPU-").lower()
    ):
        raise ValueError("profile GPU differs from the model worker device")
    torch.cuda.synchronize(0)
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
    used = next(
        (
            int(size)
            for pid, size in csv.reader(rows.splitlines())
            if int(pid) == os.getpid()
        ),
        None,
    )
    if used is None:
        raise RuntimeError("GPU driver did not report process memory for this worker")
    if reset:
        torch.cuda.reset_peak_memory_stats(0)
    return {
        "driver_mib": used,
        "tensor_bytes": torch.cuda.memory_allocated(0),
        "reserved_bytes": torch.cuda.memory_reserved(0),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
        "peak_tensor_bytes": torch.cuda.max_memory_allocated(0),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
    }
