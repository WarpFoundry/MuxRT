"""ABI 1 imports for packages that used the former combined placement module.

Generic residency lives in `runtime.residency`; CUDA allocator trimming belongs to the CUDA
device plugin. Platform code must not import this module.
"""

from runtime import residency
from runtime.residency import SessionStorage, Transfers, storages
from plugins.devices.cuda.allocator_trim import shrink_weights, trim_cuda_memory, trim_weights


class WeightResidency(residency.WeightResidency):
    """Keeps the ABI 1 CUDA methods on the residency object."""

    def trim_cuda_weights(self, mib, protected):
        return trim_weights(self, mib, protected)

    def shrink_cuda(self, target_bytes, protected, reserved_goal):
        return shrink_weights(self, target_bytes, protected, reserved_goal)


__all__ = ["SessionStorage", "Transfers", "WeightResidency", "storages", "trim_cuda_memory"]
