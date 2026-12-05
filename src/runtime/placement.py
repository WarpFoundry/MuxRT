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

    def trim_cuda_weights(self, mib, protected):
        """Measure physical credit separately from bytes removed from this store."""
        unit = 1048576
        cuda = torch.cuda
        cuda.synchronize()
        reserved, allocated = cuda.memory_reserved(), cuda.memory_allocated()
        target = mib * unit
        owned, segments = self.shrink_cuda(target, protected, reserved - target)
        returned = max(0, reserved - cuda.memory_reserved())
        freed = max(0, allocated - cuda.memory_allocated())
        return dict(removed_weight_bytes=owned, segment_weight_bytes=segments,
                    allocator_returned_bytes=returned, released_mib=min(owned, returned, freed) // unit)

    def _segment_weights(self, missing, protected):
        """Find native allocator segments whose active blocks are all owned by reloadable groups."""
        device = torch.cuda.current_device()
        owners = {}
        for (domain, key), (_, allocations) in self.groups.items():
            if domain == "cuda" and protected.isdisjoint(allocations):
                for loc in allocations:
                    owners.setdefault(loc, []).append(key)
        candidates = []
        for segment in torch.cuda.memory_snapshot():
            if segment["device"] != device or tuple(segment.get("segment_pool_id", ())) != (0, 0):
                continue
            keys = set()
            for block in segment["blocks"]:
                if block["state"] == "inactive":
                    continue
                loc = (f"cuda:{device}", block["address"])
                if (block["state"] != "active_allocated" or loc not in owners
                        or len(owners[loc]) != self.references[loc]):
                    break
                keys.update(owners[loc])
            else:
                if keys:
                    backing = {loc: size for key in keys for loc, size in self.groups["cuda", key][1].items()}
                    capacity = segment["total_size"]
                    cost = sum(backing.values()) / min(capacity, missing)
                    candidates.append((cost, capacity, keys))
        selected = set()
        for _, capacity, keys in sorted(candidates, key=lambda item: item[0]):
            selected.update(keys)
            missing -= capacity
            if missing <= 0:
                break
        return selected

    def shrink_cuda(self, target_bytes, protected, reserved_goal):
        """Meet the logical target, then check whether fragmented segments still hold the memory."""
        removed = self.shrink("cuda", target_bytes, protected)
        torch.cuda.empty_cache()
        missing = torch.cuda.memory_reserved() - reserved_goal
        segment_bytes = 0
        if missing > 0 and removed >= target_bytes and torch.cuda.get_allocator_backend() == "native":
            for key in self._segment_weights(missing, protected):
                segment_bytes += self.release("cuda", key)
            if segment_bytes:
                self.remaining["cuda"] = 0
                torch.cuda.empty_cache()
        return removed + segment_bytes, segment_bytes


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


def trim_cuda_memory(pages, prefixes, weights, protected, mib, keep_page_quota=False):
    """Shrink retained state at a safe point and report capacity returned to the device."""
    unit = 1048576
    target = mib * unit
    cuda = torch.cuda
    cuda.synchronize()
    reserved = cuda.memory_reserved()
    allocated = cuda.memory_allocated()
    pool_before = pages.allocated
    if not keep_page_quota and pages.idle_bytes() >= unit:
        pages.trim()
        cuda.empty_cache()
    removed_pages = pool_before - pages.allocated
    page_mib = min(target, removed_pages, max(0, reserved - cuda.memory_reserved()),
                   max(0, allocated - cuda.memory_allocated())) // unit
    pages.budget -= page_mib * unit

    after_pages = cuda.memory_allocated()
    entries = len(prefixes.lru) if prefixes else 0
    prefix_credit = removed_prefix = 0
    remaining = target - page_mib * unit
    if remaining and prefixes and entries:
        while after_pages - cuda.memory_allocated() < remaining and prefixes.evict_one():
            pass
        removed_prefix = max(0, after_pages - cuda.memory_allocated())
        old_budget = prefixes.budget
        prefixes.budget = max(old_budget - removed_prefix, prefixes.used)
        cuda.empty_cache()
        returned = max(0, reserved - cuda.memory_reserved() - page_mib * unit)
        prefix_credit = min(old_budget - prefixes.budget, removed_prefix, returned)
    remaining -= prefix_credit
    weights_removed = segment_bytes = 0
    if remaining > 0:
        weights_removed, segment_bytes = weights.shrink_cuda(remaining, protected, reserved - target)
    returned = max(0, reserved - cuda.memory_reserved())
    released = min(page_mib * unit + prefix_credit + weights_removed,
                   returned, max(0, allocated - cuda.memory_allocated()))
    return dict(removed_page_bytes=removed_pages, page_released_mib=page_mib, kv_budget_bytes=pages.budget,
                evicted_prefix_entries=entries - (len(prefixes.lru) if prefixes else 0),
                prefix_budget_bytes=prefixes.budget if prefixes else 0,
                removed_prefix_bytes=removed_prefix, confirmed_prefix_bytes=prefix_credit,
                removed_weight_bytes=weights_removed, segment_weight_bytes=segment_bytes,
                allocator_returned_bytes=returned, released_mib=released // unit)
