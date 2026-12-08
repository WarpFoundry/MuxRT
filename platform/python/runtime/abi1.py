"""Frozen ABI 1 wire names and inference rules.

ABI 1 shipped with a single pooled device family, so its wire format spells that family's name
and older inventories leave the pool domain implicit. This module is the only place in the
platform that may know those names. New providers declare ``pool_domain`` on their compute
queues and never reach the inference below.
"""
from runtime.extension import IncompatibleTarget

# Wire name of the device-pool memory backing in plans, releases and evidence.
DEVICE_POOL_BACKING = "cuda-async-pool"
MEMORY_BACKINGS = ("unmanaged", DEVICE_POOL_BACKING, "worker-fixed")

_POOLED_FAMILY = "cuda"


def legacy_pool_domain(device, queue):
    """Pool domain of a queue that predates the ``pool_domain`` declaration."""
    domains = queue["memory_domains"]
    prefix = _POOLED_FAMILY + ":"
    if device.startswith(prefix) and device in domains:
        return device
    if queue["provider"] == _POOLED_FAMILY:
        pools = [domain for domain in domains if domain.startswith(prefix)]
        if len(pools) != 1:
            raise IncompatibleTarget(f"{device} requires one physical pool domain")
        return pools[0]
    return None
