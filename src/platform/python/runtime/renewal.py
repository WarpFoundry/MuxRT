"""Return confirmed device loans to repeatedly used, independently reloadable weight tensors."""

from dataclasses import dataclass
from time import perf_counter

MIB = 1048576


@dataclass
class WeightLoan:
    sizes: dict[str, int]
    mib: int
    hits: int = 0

    @property
    def retained_quota(self):
        return sum(self.sizes.values()) - self.mib * MIB


class WeightRenewal:
    """The model owns reconstruction. This instance owns credits and access history."""

    def __init__(self, storage, device, synchronize, release_cache=None):
        self.storage = storage
        self.device = device
        self.synchronize = synchronize
        # Returns cached allocator blocks to the device after a failed rebuild.
        self.release_cache = release_cache
        self.loans = {}
        self.restored = {}
        self.ever_restored = False
        self.step_misses = {}
        self.loan_for_key = {}

    def pool_bytes(self):
        if self.loans or self.ever_restored:
            backed = sum(self.restored.values())
            return backed + sum(
                loan.retained_quota for loan in self.loans.values()
            ), backed

    def record_miss(self, device, key):
        owner = self.loan_for_key.get(key) if device == self.device else None
        if owner is None:
            return
        if owner not in self.step_misses:
            self.step_misses[owner] = (perf_counter(), set())
            self.loans[owner].hits += 1
        self.step_misses[owner][1].add(key)

    def demand(self):
        eligible = (key for key in self.step_misses if self.loans[key].hits >= 2)
        key = min(
            eligible,
            key=lambda k: (self.loans[k].mib, -self.loans[k].hits, k),
            default=None,
        )
        if key is not None:
            # Time through the synchronized safe point includes conversion and
            # the remainder of the step. Measuring adds no device fence.
            demand = dict(object="weight/" + key)
            started, used = self.step_misses[key]
            if len(used) == len(self.loans[key].sizes):
                demand["setup_ms"] = (perf_counter() - started) * 1000
            return demand

    def sizes_before_trim(self):
        return {
            key: sum(allocations.values())
            for (domain, key), (tensors, allocations) in self.storage.groups.items()
            if domain == self.device
            and isinstance(key, str)
            and set(tensors) == {"weight"}
            and all(self.storage.references[loc] == 1 for loc in allocations)
        }

    def record_release(self, before, report):
        removed = {
            key: size
            for key, size in before.items()
            if (self.device, key) not in self.storage.groups
        }
        # A later view can share a restored parameter's storage. Stop reporting
        # this owner's backing when its own group retires, even in that case.
        self.restored = {
            key: size
            for key, size in self.restored.items()
            if (self.device, key) in self.storage.groups
        }
        # Other object classes have first claim on the physical receipt.
        available = report["released_mib"] - report.get("page_released_mib", 0)
        available -= (report.get("confirmed_prefix_bytes", 0) + MIB - 1) // MIB
        available -= sum(report.get("released_objects_mib", {}).values())
        total = sum(removed.values())
        credit = min(available, total // MIB)
        if credit <= 0:
            return
        # The scheduler grants whole MiB. A fractional or partially confirmed
        # trim keeps its unpaid bytes reserved and can rebuild the set together.
        if credit * MIB == total and all(size % MIB == 0 for size in removed.values()):
            loans = [
                WeightLoan({key: size}, size // MIB) for key, size in removed.items()
            ]
        else:
            loans = [WeightLoan(removed, credit)]
        for loan in loans:
            owner = next(iter(loan.sizes))
            self.loans[owner] = loan
            self.loan_for_key.update(dict.fromkeys(loan.sizes, owner))
            report.setdefault("released_objects_mib", {})["weight/" + owner] = loan.mib

    def _rebuild(self, loan, materialize):
        values = {}
        seen = set()
        for key, size in loan.sizes.items():
            tensor = materialize(key)
            backing = tensor.untyped_storage()
            loc = (str(backing.device), backing.data_ptr())
            if (
                tensor.device.type != self.device
                or backing.nbytes() != size
                or loc in self.storage.references
                or loc in seen
            ):
                return None
            seen.add(loc)
            values[key] = tensor
        self.synchronize()
        return values

    def renew(self, owner, mib, materialize):
        import torch

        loan = self.loans.get(owner)
        if (
            loan is None
            or loan.mib != mib
            or any((self.device, key) in self.storage.groups for key in loan.sizes)
        ):
            return False
        try:
            values = self._rebuild(loan, materialize)
        except torch.OutOfMemoryError:
            values = None
        if values is None:
            if self.release_cache is not None:
                self.release_cache()
            return False
        # Publish after the entire set is ready. Other misses retain their
        # existing streaming budget and cannot consume this object's grant.
        remaining = self.storage.remaining[self.device]
        self.storage.remaining[self.device] += sum(loan.sizes.values())
        for key, tensor in values.items():
            self.storage.retain(self.device, key, {"weight": tensor})
            del self.loan_for_key[key]
        self.storage.remaining[self.device] = remaining
        self.restored.update(loan.sizes)
        self.ever_restored = True
        del self.loans[owner]
        self.step_misses.pop(owner, None)
        return True
