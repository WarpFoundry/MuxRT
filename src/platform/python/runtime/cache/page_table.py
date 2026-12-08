"""Pages and immutable page tables. Sealed pages are shared across snapshots by reference."""
from dataclasses import dataclass


class Page:
    """One physical page. Dropping the last reference retires its buffer to the pool together
    with the device events that must complete before the storage is reused or freed."""

    def __init__(self, pool, buffer):
        self.pool = pool
        self.buffer = buffer
        self.last_write = None
        self.readers = {}
        self.written = 0
        self.partial_views = 0

    @property
    def tensor(self):
        return self.buffer.data

    def uses(self):
        if self.last_write is not None:
            yield self.last_write
        yield from self.readers.values()

    def __del__(self):
        self.pool.retired.append((self.buffer, tuple(self.uses())))


@dataclass(frozen=True)
class PageTable:
    pages: tuple
    length: int

    @property
    def partial_tail(self):
        if self.pages and self.length % self.pages[-1].pool.width:
            return self.pages[-1]
        return None

    def __post_init__(self):
        if tail := self.partial_tail:
            tail.partial_views += 1

    def __del__(self):
        if tail := self.partial_tail:
            tail.partial_views -= 1

    def fork(self):
        """Give another logical owner an independent view of the same physical pages."""
        return PageTable(self.pages, self.length) if self.partial_tail else self

    def __copy__(self):
        return self.fork()

    def can_extend_tail(self):
        tail = self.partial_tail
        return tail is not None and tail.partial_views == 1 and tail.written == self.length % tail.pool.width
