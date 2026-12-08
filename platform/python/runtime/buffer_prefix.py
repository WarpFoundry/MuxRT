"""Instance-private prefix checkpoints for models with host-accessible state buffers."""

import ctypes
import itertools
import mmap
from time import perf_counter

from runtime.prefix_cache import HostPrefixStore


class _BufferImage:
    def __init__(self, buffers):
        self.parts = [memoryview(buffer).cast("B") for buffer in buffers]
        self.payload_bytes = sum(part.nbytes for part in self.parts)
        self.allocation_bytes = self.payload_bytes + (
            -self.payload_bytes % mmap.PAGESIZE
        )


class _BufferCodec:
    layout = staticmethod(_BufferImage)

    @staticmethod
    def to_host(buffers, layout):
        mapping = mmap.mmap(-1, layout.allocation_bytes, flags=mmap.MAP_PRIVATE)
        at = 0
        sizes = []
        for part in layout.parts:
            end = at + part.nbytes
            mapping[at:end] = part
            at = end
            sizes.append(part.nbytes)
        return (mapping, sizes), {("cpu:0", id(mapping)): layout.allocation_bytes}


class BufferPrefixPool:
    """Store committed state in one physical host pool owned by one model instance.

    Keys describe all model inputs and computation choices through each saved boundary.
    Budget excludes live request buffers, which belong to the session.
    """

    def __init__(self, budget_bytes, share_scope):
        if budget_bytes <= 0 or not isinstance(share_scope, str) or not share_scope:
            raise ValueError(
                "a prefix pool requires a positive budget and a nonempty share scope"
            )
        self.scope = share_scope
        self._store = HostPrefixStore(budget_bytes, _BufferCodec())

    def publish(self, scope, keys, buffers):
        if scope == self.scope and len(keys):
            self._store.save(keys, buffers)

    def restore_into(self, scope, keys, buffers, *, limit=None):
        """Restore to caller-owned buffers, or use a factory(position, byte_lengths)."""
        info = {
            "matched_units": 0,
            "restored_units": 0,
            "resident_bytes": {},
            "copied_bytes": 0,
        }
        if scope != self.scope:
            return info
        match = self._store.index.match(keys, len(keys) if limit is None else limit)
        info["matched_units"] = match.matched_tokens
        if match.state is None:
            return info
        (mapping, sizes), payload = match.state
        start = perf_counter()
        if callable(buffers):
            buffers = buffers(match.restored_tokens, tuple(sizes))
        views = [memoryview(buffer).cast("B") for buffer in buffers]
        if len(views) != len(sizes) or any(
            view.readonly or view.nbytes != size for view, size in zip(views, sizes)
        ):
            raise ValueError(
                "restore requires one writable buffer of the committed size per state part"
            )
        # Validate the full destination set before mutating any part of the live state.
        ranges = []
        for view in views:
            if view.nbytes:
                address = ctypes.addressof(ctypes.c_char.from_buffer(view))
                ranges.append((address, address + view.nbytes))
        ranges.sort()
        if any(end > start for (_, end), (start, _) in itertools.pairwise(ranges)):
            raise ValueError("prefix restore destinations overlap")
        source = memoryview(mapping)
        at = 0
        for view in views:
            end = at + view.nbytes
            view[:] = source[at:end]
            at = end
        match.confirm_restore()
        return dict(
            info,
            restored_units=match.restored_tokens,
            resident_bytes=dict(match.device_bytes),
            copied_bytes=payload,
            restore_ms=(perf_counter() - start) * 1000,
        )

    def resident_pool_bytes(self):
        return {"cpu:0": self._store.pool_resources()}

    def resident_demand(self):
        report = {"reclaimable_mib": {"cpu:0": self._store.index.used >> 20}}
        target = self._store.growth_target()
        if target is not None:
            report["optional_cache_growth"] = {
                "domain": "cpu:0",
                "debt_target_mib": target,
            }
        return report

    def revoke_pool(self, domain, mib):
        if domain != "cpu:0":
            raise ValueError("host prefix pool requires cpu:0")
        return self._store.lend(mib)

    def grow_cache(self, domain, mib):
        if domain != "cpu:0":
            raise ValueError("host prefix pool requires cpu:0")
        self._store.index.repay(mib)

    def trim_memory(self, domain, mib, *, keep_page_quota=False):
        if domain != "cpu:0" or mib <= 0:
            raise ValueError("host prefix trim requires cpu:0 and a positive target")
        return self._store.trim(mib) | self.resident_demand()
