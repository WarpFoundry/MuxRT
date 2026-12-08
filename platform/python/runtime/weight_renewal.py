"""ABI 1 imports for packages that used the former weight renewal module.

Platform code uses `runtime.renewal`, where the device cache release is injected.
"""

from runtime import renewal
from runtime.renewal import MIB, WeightLoan


class WeightRenewal(renewal.WeightRenewal):
    """Keeps the ABI 1 behaviour of releasing the CUDA cache for the "cuda" device."""

    def __init__(self, storage, device, synchronize, release_cache=None):
        if release_cache is None and device == "cuda":
            import torch

            release_cache = torch.cuda.empty_cache
        super().__init__(storage, device, synchronize, release_cache)


__all__ = ["MIB", "WeightLoan", "WeightRenewal"]
