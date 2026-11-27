"""Physical storage ownership and synchronous transfers for an executor instance."""
from collections import Counter

import torch


def storages(tensors):
    """Group views by their backing storage, including bytes outside the view."""
    allocations = {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        if storage.nbytes():
            location = (str(storage.device), storage.data_ptr())
            allocations[location] = storage.nbytes()
    return allocations


class WeightResidency:
    """Retain reloadable groups within each device's byte budget."""

    def __init__(self, budgets):
        self.remaining = dict(budgets)
        self.groups = {}
        self.references = Counter()
        self.bytes_by_device = Counter()

    def get(self, device, key):
        entry = self.groups.get((device, key))
        return entry[0] if entry else None

    def retain(self, device, key, tensors):
        group = (device, key)
        if group in self.groups:
            raise ValueError("weight group already retained")
        if any(t.device.type != device for t in tensors.values()):
            raise ValueError("weight group placed on a different device")
        allocations = storages(tensors.values())
        cost = sum(size for loc, size in allocations.items() if loc not in self.references)
        if cost > self.remaining[device]:
            return False
        self.groups[group] = tensors, allocations
        self.references.update(allocations.keys())
        self.remaining[device] -= cost
        self.bytes_by_device[device] += cost
        return True

    def release(self, device, key):
        _, allocations = self.groups.pop((device, key))
        released = 0
        for loc, size in allocations.items():
            self.references[loc] -= 1
            if not self.references[loc]:
                del self.references[loc]
                released += size
        self.remaining[device] += released
        self.bytes_by_device[device] -= released
        return released

    def shrink(self, device, target_bytes):
        """Lower the retained-weight ceiling without invalidating live session state."""
        released = 0
        for domain, key in reversed(tuple(self.groups)):
            if released >= target_bytes:
                break
            if domain == device:
                released += self.release(domain, key)
        # Pressure revokes unused headroom too. Resume by streaming dropped groups.
        if released:
            self.remaining[device] = 0
        return released


class Transfers:
    """Place a tensor synchronously and count only copies across physical devices."""

    def __init__(self):
        self.bytes_by_role = Counter()
        self.bytes_by_route = Counter()

    def move(self, tensor, device, role):
        placed = tensor.to(device, non_blocking=False)
        if placed.device != tensor.device:
            size = tensor.numel() * tensor.element_size()
            self.bytes_by_route[f"{tensor.device}->{placed.device}"] += size
            self.bytes_by_role[role] += size
        return placed

    def report(self):
        return dict(bytes_by_role=dict(self.bytes_by_role), bytes_by_route=dict(self.bytes_by_route))
