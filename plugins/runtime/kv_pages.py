"""Instance-local CUDA KV pages. Immutable page tables share sealed pages across snapshots."""
from dataclasses import dataclass

import torch


class Page:
    def __init__(self, pool, tensor):
        self.pool = pool
        self.tensor = tensor
        self.event = None

    def __del__(self):
        self.pool.retired.append((self.tensor, self.event))


@dataclass(frozen=True)
class PageTable:
    pages: tuple
    length: int


class KVPagePool:
    def __init__(self, width, budget_bytes):
        if width not in (8, 16, 32, 64) or budget_bytes <= 0:
            raise ValueError("KV pool requires a positive budget and page width 8, 16, 32 or 64")
        self.width = width
        self.maximum = self.budget = budget_bytes
        self.allocated = 0
        self.retired = []
        self.reuses = 0
        self.tail_copies = 0
        self.evict_prefix = None

    def acquire(self, template, device=None):
        heads, _, dim = template.shape
        device = torch.device(device) if device is not None else template.device
        shape = (2, heads, self.width, dim)
        size = 2 * heads * self.width * dim * template.element_size()
        while True:
            for i in range(len(self.retired) - 1, -1, -1):
                tensor, event = self.retired[i]
                if tensor.shape == shape and tensor.device == device and tensor.dtype == template.dtype:
                    self.retired.pop(i)
                    if event is not None:
                        torch.cuda.current_stream(tensor.device).wait_event(event)
                    self.reuses += 1
                    return Page(self, tensor)
                del tensor
            if self.allocated + size > self.budget:
                self.trim()
            if self.allocated + size <= self.budget:
                break
            if self.evict_prefix is None or not self.evict_prefix():
                raise MemoryError("KV page pool exhausted")
        tensor = template.new_empty(shape, device=device)
        self.allocated += size
        return Page(self, tensor)

    def trim(self):
        retained = []
        for tensor, event in self.retired:
            if event is not None and not event.query():
                retained.append((tensor, event))
            else:
                self.allocated -= tensor.numel() * tensor.element_size()
        self.retired = retained

    def required_bytes(self, append_bytes):
        return self.allocated - self.idle_bytes() + append_bytes

    def growth_mib(self, append_bytes):
        if self.budget == self.maximum:
            return 0
        needed = min(self.maximum, self.required_bytes(append_bytes)) - self.budget
        return max(0, (needed + 1048575) // 1048576)

    def grow(self, mib):
        new = self.budget + mib * 1048576
        if mib <= 0 or new > self.maximum:
            raise ValueError("KV grant exceeds the plan ceiling")
        self.budget = new

    def idle_bytes(self):
        return sum(t.numel() * t.element_size() for t, _ in self.retired)

    @staticmethod
    def wait(pages, stream):
        for event in {page.event for page in pages if page.event is not None}:
            stream.wait_event(event)

    @staticmethod
    def record(pages, stream):
        event = stream.record_event()
        for page in pages:
            page.tensor.record_stream(stream)
            page.event = event

    def append(self, past, key, value):
        # Inputs have [KV heads, new positions, head width]. Only a partial tail is copied.
        pages = list(past.pages)
        start = past.length % self.width
        stream = torch.cuda.current_stream(key.device)
        written = []
        read = []
        pos = 0
        try:
            while pos < key.shape[1]:
                page = self.acquire(key)
                written.append(page)
                if start:
                    old = pages.pop()
                    read.append(old)
                    self.wait([old], stream)
                    page.tensor[:, :, :start].copy_(old.tensor[:, :, :start])
                    self.tail_copies += 1
                count = min(self.width - start, key.shape[1] - pos)
                page.tensor[0, :, start:start+count].copy_(key[:, pos:pos+count])
                page.tensor[1, :, start:start+count].copy_(value[:, pos:pos+count])
                pages.append(page)
                pos += count
                start = 0
        finally:
            self.record(read + written, stream)
        return PageTable(tuple(pages), past.length + pos)

    def restore(self, key, value, device, transfers):
        pages = []
        stream = torch.cuda.current_stream(device)
        try:
            for start in range(0, key.shape[1], self.width):
                page = self.acquire(key, stream.device)
                pages.append(page)
                end = min(start + self.width, key.shape[1])
                for plane, tensor in enumerate((key, value)):
                    transfers.copy_into(page.tensor[plane, :, :end-start], tensor[:, start:end], "checkpoint_restore")
        finally:
            self.record(pages, stream)
        return PageTable(tuple(pages), key.shape[1])

    def export(self, table, transfers):
        # Store only valid tokens in the portable, contiguous checkpoint layout.
        first = table.pages[0].tensor
        _, heads, _, dim = first.shape
        result = [torch.empty((heads, table.length, dim), dtype=first.dtype) for _ in range(2)]
        stream = torch.cuda.current_stream(first.device)
        self.wait(table.pages, stream)
        try:
            for idx, page in enumerate(table.pages):
                start = idx * self.width
                end = min(start + self.width, table.length)
                for plane, dest in enumerate(result):
                    transfers.copy_into(dest[:, start:end], page.tensor[plane, :, :end-start], "checkpoint_export")
        finally:
            self.record(table.pages, stream)
        return result

    def metrics(self):
        idle = self.idle_bytes()
        return dict(allocated_bytes=self.allocated, unreferenced_bytes=idle,
                    live_bytes=self.allocated-idle, budget_bytes=self.budget,
                    page_reuses=self.reuses, tail_copies=self.tail_copies)
