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

    def reclaimable(self, device, protected):
        if not protected:
            return self.bytes_by_device[device]
        # A group is an indivisible reload unit. A protected view pins its backing storage.
        pinned = {}
        for (domain, _), (_, allocations) in self.groups.items():
            if domain == device and not protected.isdisjoint(allocations):
                pinned.update(allocations)
        return self.bytes_by_device[device] - sum(pinned.values())

    def shrink(self, device, target_bytes, protected=frozenset()):
        """Lower the retained-weight ceiling without invalidating live session state."""
        released = 0
        for domain, key in reversed(tuple(self.groups)):
            if released >= target_bytes:
                break
            if domain == device and protected.isdisjoint(self.groups[domain, key][1]):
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

    def move(self, tensor, device, role, *, dense_copy=False):
        if dense_copy:
            placed = tensor.to(device, copy=True, memory_format=torch.contiguous_format)
        else:
            placed = tensor.to(device, non_blocking=False)
        self._count(tensor, placed, role)
        return placed

    def copy_into(self, destination, tensor, role):
        destination.copy_(tensor, non_blocking=False)
        self._count(tensor, destination, role)

    def _count(self, tensor, placed, role):
        if placed.device != tensor.device:
            size = tensor.numel() * tensor.element_size()
            self.bytes_by_route[f"{tensor.device}->{placed.device}"] += size
            self.bytes_by_role[role] += size

    def place_group(self, tensors, targets, role, limits):
        """Check every destination before copying. Publish the group only after all copies succeed."""
        required = Counter()
        for key, tensor in tensors.items():
            required[targets[key]] += tensor.numel() * tensor.element_size()
        for device, size in required.items():
            if device in limits and size > limits[device]:
                raise ValueError(f"{role} needs {size} bytes in {device}, allowance {limits[device]}")
        source = Counter()
        for (device, _), size in storages(tensors.values()).items():
            source[device] += size
        placed = {key: self.move(tensor, targets[key], role, dense_copy=True)
                  for key, tensor in tensors.items()}
        return placed, dict(source_storage_bytes=dict(source), destination_bytes=dict(required))

    def report(self):
        return dict(bytes_by_role=dict(self.bytes_by_role), bytes_by_route=dict(self.bytes_by_route))


def trim_cuda_memory(prefixes, weights, protected, mib):
    """Shrink retained state at a safe point and report capacity returned to the device."""
    target = mib * 1048576
    cuda = torch.cuda
    cuda.synchronize()
    reserved = cuda.memory_reserved()
    allocated = cuda.memory_allocated()
    old_budget = prefixes.budget
    entries = len(prefixes.lru)
    while allocated - cuda.memory_allocated() < target and prefixes.evict_one():
        pass
    removed = max(0, allocated - cuda.memory_allocated())
    # Retire headroom permanently. Pool pages still owned by the instance are
    # charged separately and cannot contribute to removed (allocated) bytes.
    prefixes.budget = max(old_budget - removed, prefixes.used)
    cuda.empty_cache()
    returned = max(0, reserved - cuda.memory_reserved())
    prefix_credit = min(old_budget - prefixes.budget, removed, returned)
    removed_weights = 0
    if prefix_credit < target:
        removed_weights = weights.shrink("cuda", target - prefix_credit, protected)
        cuda.empty_cache()
    returned = max(0, reserved - cuda.memory_reserved())
    return dict(evicted_prefix_entries=entries-len(prefixes.lru), prefix_budget_bytes=prefixes.budget,
                removed_prefix_bytes=removed, confirmed_prefix_bytes=prefix_credit, removed_weight_bytes=removed_weights,
                allocator_returned_bytes=returned, released_mib=min(prefix_credit + removed_weights, returned, max(0, allocated - cuda.memory_allocated())) // 1048576)
