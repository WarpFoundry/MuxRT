"""Bind worker-local memory operations to the configured device implementation."""
from importlib import import_module
import os


def bind_worker_memory():
    """Capture the launch selection before model code runs. Import on the first memory command."""
    selected = os.environ.get("MUXRT_WORKER_MEMORY_PROVIDER")

    def provider(domain):
        if selected is not None:
            return import_module(selected)
        # Original ABI 1 catalogs do not identify their CUDA allocator explicitly.
        if domain.startswith("cuda:"):
            return import_module("plugins.devices.cuda.device_plugin")
        raise ValueError(f"no worker memory provider selected for {domain}")

    return provider


def attach_memory_feedback(progress, report):
    """Merge the instance's memory receipt into a successful model progress row."""
    telemetry = progress.get("telemetry")
    if telemetry is None:
        progress["telemetry"] = dict(report)
    else:
        telemetry.update(report)
