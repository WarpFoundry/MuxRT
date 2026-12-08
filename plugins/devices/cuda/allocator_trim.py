"""CUDA caching-allocator trimming for weights, KV pages and prefixes at a safe point.

The platform tracks which storages are reloadable (`runtime.residency.WeightResidency`); only
this plugin knows how the CUDA allocator maps them onto segments it can return to the driver.
"""
import torch


def trim_weights(residency, mib, protected):
    """Measure physical credit separately from bytes removed from this store."""
    unit = 1048576
    cuda = torch.cuda
    cuda.synchronize()
    reserved, allocated = cuda.memory_reserved(), cuda.memory_allocated()
    target = mib * unit
    owned, segments = shrink_weights(residency, target, protected, reserved - target)
    returned = max(0, reserved - cuda.memory_reserved())
    freed = max(0, allocated - cuda.memory_allocated())
    return dict(removed_weight_bytes=owned, segment_weight_bytes=segments,
                allocator_returned_bytes=returned, released_mib=min(owned, returned, freed) // unit)

def _segment_weights(residency, missing, protected):
    """Find native allocator segments whose active blocks are all owned by reloadable groups."""
    device = torch.cuda.current_device()
    owners = {}
    for (domain, key), (_, allocations) in residency.groups.items():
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
                    or len(owners[loc]) != residency.references[loc]):
                break
            keys.update(owners[loc])
        else:
            if keys:
                backing = {loc: size for key in keys for loc, size in residency.groups["cuda", key][1].items()}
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

def shrink_weights(residency, target_bytes, protected, reserved_goal):
    """Meet the logical target, then check whether fragmented segments still hold the memory."""
    removed = residency.shrink("cuda", target_bytes, protected)
    torch.cuda.empty_cache()
    missing = torch.cuda.memory_reserved() - reserved_goal
    segment_bytes = 0
    if missing > 0 and removed >= target_bytes and torch.cuda.get_allocator_backend() == "native":
        for key in _segment_weights(residency, missing, protected):
            segment_bytes += residency.release("cuda", key)
        if segment_bytes:
            residency.remaining["cuda"] = 0
            torch.cuda.empty_cache()
    return removed + segment_bytes, segment_bytes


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
        weights_removed, segment_bytes = shrink_weights(weights, remaining, protected, reserved - target)
    returned = max(0, reserved - cuda.memory_reserved())
    released = min(page_mib * unit + prefix_credit + weights_removed,
                   returned, max(0, allocated - cuda.memory_allocated()))
    return dict(removed_page_bytes=removed_pages, page_released_mib=page_mib, kv_budget_bytes=pages.budget,
                evicted_prefix_entries=entries - (len(prefixes.lru) if prefixes else 0),
                prefix_budget_bytes=prefixes.budget if prefixes else 0,
                removed_prefix_bytes=removed_prefix, confirmed_prefix_bytes=prefix_credit,
                removed_weight_bytes=weights_removed, segment_weight_bytes=segment_bytes,
                allocator_returned_bytes=returned, released_mib=released // unit)
