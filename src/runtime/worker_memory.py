"""Resolve the device memory implementation inside one worker process."""
from importlib import import_module
import os


def worker_memory_provider(domain):
    """Resolve worker-local memory hooks only when the host requests a device operation."""
    name = os.environ.get("MUXRT_WORKER_MEMORY_PROVIDER")
    if name is None:
        # Original ABI 1 catalogs do not identify their CUDA allocator explicitly.
        if not domain.startswith("cuda:"):
            raise ValueError(f"no worker memory provider selected for {domain}")
        name = "plugins.devices.cuda.device_plugin"
    return import_module(name)
