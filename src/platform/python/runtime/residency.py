"""Physical storage ownership and synchronous transfers for an executor instance."""
from collections import Counter
from bisect import bisect_right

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


class SessionStorage:
    """Track private-state storage identities without extending tensor lifetimes."""

    def __init__(self):
        self.by_session = {}
        self.references = Counter()
        self.shared = {}

    def replace(self, ident, tensors):
        current = storages(tensors)
        old = self.by_session.get(ident, {})
        for key in current.keys() - old.keys():
            self.references[key] += 1
            if self.references[key] == 2:
                self.shared[key] = current[key]
        self._release(old.keys() - current.keys())
        self.by_session[ident] = current

    def remove(self, ident):
        self._release(self.by_session.pop(ident, {}).keys())

    def _release(self, keys):
        for key in keys:
            self.references[key] -= 1
            if self.references[key] == 1:
                del self.shared[key]
            elif not self.references[key]:
                del self.references[key]

    def shared_bytes(self, excluded):
        totals = Counter()
        for key, size in self.shared.items():
            if key not in excluded:
                totals[key[0]] += size
        return totals

    def private_bytes(self, ident, excluded):
        totals = Counter()
        for key, size in self.by_session[ident].items():
            if self.references[key] == 1 and key not in excluded:
                totals[key[0]] += size
        return totals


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
        if target_bytes <= 0:
            return 0
        candidates = [(sum(allocations.values()), key) for (domain, key), (_, allocations)
                      in self.groups.items() if domain == device and protected.isdisjoint(allocations)]
        # Prefer the largest reload unit that fits the outstanding request. If
        # every unit is larger, take the smallest. Counts below use actual frees
        # because aliases in other groups may still own the same storage.
        candidates.sort(key=lambda entry: entry[0])
        released = 0
        while released < target_bytes and candidates:
            need = target_bytes - released
            end = bisect_right(candidates, need, key=lambda entry: entry[0])
            index = max(0, end - 1)
            if (0 < end < len(candidates) and candidates[index][0] < need
                    and sum(size for size, _ in candidates[:end]) < need):
                # Even all smaller units together would still require this one.
                index = end
            _, key = candidates.pop(index)
            released += self.release(device, key)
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
            self.record_transfer(tensor.device, placed.device, size, role)

    def record_transfer(self, source, destination, size, role):
        """Record bytes transferred by a package-owned operation after completion."""
        if source != destination:
            self.bytes_by_route[f"{source}->{destination}"] += size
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
