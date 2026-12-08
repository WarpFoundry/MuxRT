"""Bind worker-local memory operations to the configured device implementation."""
from importlib import import_module
import json
import os
from pathlib import Path

# Frozen ABI 1 table: which provider an unmarked catalog used for each pool family.
ABI1_LEGACY = Path(__file__).with_name("abi1_legacy.json")


def unmarked_provider(domain):
    """The provider an ABI 1 catalog without a memory selection implied for this domain."""
    family, colon, _ = domain.partition(":")
    if not colon:
        return None
    return json.loads(ABI1_LEGACY.read_text())["unmarked_catalog_worker_memory"].get(family)


def bind_worker_memory():
    """Capture the launch selection before model code runs. Import on the first memory command."""
    selected = os.environ.get("MUXRT_WORKER_MEMORY_PROVIDER")

    def provider(domain):
        if selected is not None:
            return import_module(selected)
        # Original ABI 1 catalogs do not identify their allocator explicitly.
        if (legacy := unmarked_provider(domain)) is not None:
            return import_module(legacy)
        raise ValueError(f"no worker memory provider selected for {domain}")

    return provider


def attach_memory_feedback(progress, report):
    """Merge the instance's memory receipt into a successful model progress row."""
    telemetry = progress.get("telemetry")
    if telemetry is None:
        progress["telemetry"] = dict(report)
    else:
        telemetry.update(report)
