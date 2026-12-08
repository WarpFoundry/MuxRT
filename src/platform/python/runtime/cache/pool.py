"""Page pool budget, reuse and event-ordered retirement, independent of the device.

The device side is a ``DeviceAllocator``:

* ``alloc(spec)`` returns a new buffer for a page of ``spec``;
* ``free(buffer)`` gives storage back to the device once its events have completed;
* ``nbytes(buffer)`` is the storage the buffer holds;
* ``fits(buffer, spec)`` tells whether a retired buffer can back a page of ``spec``;
* ``event_wait(events, buffer)`` orders later work on the buffer after ``events`` and returns
  an event marking that point;
* ``event_done(event)`` reports whether the device finished the work behind ``event``.

A buffer is reused or freed only after every event recorded on it completed, so the device
never sees storage change under an access still in flight.
"""
from dataclasses import asdict, dataclass

from .page_table import Page

MIB = 1 << 20
WIDTHS = (8, 16, 32, 64)


@dataclass(frozen=True)
class PoolReceipt:
    """What one pool holds for one device and layout, reported through the memory ledger."""

    device: str
    layout: str
    granted_mib: int
    used_mib: int
    revocable_mib: int

    def as_dict(self):
        return asdict(self)


class PagePool:
    def __init__(self, width, budget_bytes, allocator, *, layout="native"):
        if width not in WIDTHS or budget_bytes <= 0:
            raise ValueError("KV pool requires a positive budget and page width 8, 16, 32 or 64")
        self.allocator = allocator
        self.layout = layout
        self.width = width
        self.maximum = self.budget = budget_bytes
        self.allocated = 0
        self.retired = []
        self.reuses = 0
        self.evict_prefix = None

    def take(self, spec, size):
        """A page of ``spec`` that needs ``size`` bytes when newly allocated: a retired buffer
        if one fits, else new storage within the budget, evicting prefixes when allowed."""
        while True:
            for i in range(len(self.retired) - 1, -1, -1):
                buffer, events = self.retired[i]
                if self.allocator.fits(buffer, spec):
                    self.retired.pop(i)
                    page = Page(self, buffer)
                    if events:
                        # Preserve the dependency even if the new owner abandons the page before writing.
                        page.last_write = self.allocator.event_wait(events, buffer)
                    self.reuses += 1
                    return page
                del buffer
            if self.allocated + size > self.budget:
                self.trim()
            if self.allocated + size <= self.budget:
                break
            if self.evict_prefix is None or not self.evict_prefix():
                raise MemoryError("KV page pool exhausted")
        buffer = self.allocator.alloc(spec)
        self.allocated += size
        return Page(self, buffer)

    def _complete(self, events, seen):
        for event in events:
            if event not in seen:
                seen[event] = self.allocator.event_done(event)
            if not seen[event]:
                return False
        return True

    def releasable_bytes(self):
        seen = {}
        return sum(self.allocator.nbytes(buffer) for buffer, events in self.retired
                   if self._complete(events, seen))

    def trim(self):
        retained = []
        seen = {}
        for buffer, events in self.retired:
            if not self._complete(events, seen):
                retained.append((buffer, events))
            else:
                self.allocated -= self.allocator.nbytes(buffer)
                self.allocator.free(buffer)
        self.retired = retained

    def idle_bytes(self):
        return sum(self.allocator.nbytes(buffer) for buffer, _ in self.retired)

    def required_bytes(self, append_bytes):
        return self.allocated - self.idle_bytes() + append_bytes

    def append_capacity(self, length, page_group_bytes, reusable_tail_bytes=0):
        """Positions writable under the current grant, including exclusively held tail storage."""
        free = self.budget - self.required_bytes(0)
        groups = (free + reusable_tail_bytes) // page_group_bytes
        return max(0, groups * self.width - length % self.width)

    def growth_mib(self, append_bytes):
        if self.budget == self.maximum:
            return 0
        needed = min(self.maximum, self.required_bytes(append_bytes)) - self.budget
        return max(0, (needed + MIB - 1) // MIB)

    def revocable_mib(self):
        return (self.budget - self.allocated) // MIB

    def revoke(self, requested_mib):
        if requested_mib <= 0:
            raise ValueError("pool revocation must be positive")
        revoked = min(requested_mib, self.revocable_mib())
        self.budget -= revoked * MIB
        return revoked

    def grow(self, mib):
        new = self.budget + mib * MIB
        if mib <= 0 or new > self.maximum:
            raise ValueError("KV grant exceeds the plan ceiling")
        self.budget = new

    def receipt(self, device):
        return PoolReceipt(device=device, layout=self.layout, granted_mib=self.budget // MIB,
                           used_mib=-(-self.allocated // MIB), revocable_mib=self.revocable_mib())

    def metrics(self):
        idle = self.idle_bytes()
        ready = self.releasable_bytes()
        return dict(allocated_bytes=self.allocated, unreferenced_bytes=idle,
                    releasable_bytes=ready, pending_device_bytes=idle-ready,
                    live_bytes=self.allocated-idle, budget_bytes=self.budget,
                    page_reuses=self.reuses)
