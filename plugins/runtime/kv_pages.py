"""Instance-local CUDA KV pages. Immutable page tables share sealed pages across snapshots."""
from dataclasses import dataclass

import torch


@dataclass
class PageBuffer:
    data: torch.Tensor
    scales: torch.Tensor | None

    @property
    def size(self):
        return self.data.untyped_storage().nbytes()


class Page:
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


class KVPagePool:
    def __init__(self, width, budget_bytes, kv_format="native"):
        if width not in (8, 16, 32, 64) or budget_bytes <= 0:
            raise ValueError("KV pool requires a positive budget and page width 8, 16, 32 or 64")
        if kv_format not in ("native","int8-token-head"):
            raise ValueError(f"unsupported KV page format {kv_format}")
        self.quantized = kv_format == "int8-token-head"
        self.width = width
        self.maximum = self.budget = budget_bytes
        self.allocated = 0
        self.retired = []
        self.reuses = 0
        self.tail_copies = 0
        self.tail_extensions = 0
        self.evict_prefix = None

    def acquire(self, template, device=None):
        heads, _, dim = template.shape
        device = torch.device(device) if device is not None else template.device
        shape = (2, heads, self.width, dim)
        rows = 2 * heads * self.width
        dtype = torch.int8 if self.quantized else template.dtype
        size = rows * (dim + 4 if self.quantized else dim * template.element_size())
        while True:
            for i in range(len(self.retired) - 1, -1, -1):
                buffer, events = self.retired[i]
                tensor = buffer.data
                if tensor.shape == shape and tensor.device == device and tensor.dtype == dtype:
                    self.retired.pop(i)
                    page = Page(self, buffer)
                    if events:
                        stream = torch.cuda.current_stream(tensor.device)
                        for event in events:
                            stream.wait_event(event)
                        # Preserve the dependency even if the new owner abandons the page before writing.
                        page.last_write = stream.record_event()
                    self.reuses += 1
                    return page
                del tensor, buffer
            if self.allocated + size > self.budget:
                self.trim()
            if self.allocated + size <= self.budget:
                break
            if self.evict_prefix is None or not self.evict_prefix():
                raise MemoryError("KV page pool exhausted")
        if self.quantized:
            storage = torch.empty(size,device=device,dtype=torch.int8)
            data = storage[:rows*dim].view(shape)
            scales = storage[rows*dim:].view(torch.float32).view(2, heads, self.width)
            buffer = PageBuffer(data,scales)
        else:
            buffer = PageBuffer(template.new_empty(shape, device=device),None)
        self.allocated += size
        return Page(self, buffer)

    @staticmethod
    def _complete(events, seen):
        for event in events:
            if event not in seen:
                seen[event] = event.query()
            if not seen[event]:
                return False
        return True

    def releasable_bytes(self):
        seen = {}
        return sum(buffer.size for buffer, events in self.retired if self._complete(events, seen))

    def trim(self):
        retained = []
        seen = {}
        for buffer, events in self.retired:
            if not self._complete(events, seen):
                retained.append((buffer, events))
            else:
                self.allocated -= buffer.size
        self.retired = retained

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
        return max(0, (needed + 1048575) // 1048576)

    def revocable_mib(self):
        return (self.budget - self.allocated) // 1048576

    def revoke(self, requested_mib):
        if requested_mib <= 0:
            raise ValueError("pool revocation must be positive")
        revoked = min(requested_mib, self.revocable_mib())
        self.budget -= revoked * 1048576
        return revoked

    def grow(self, mib):
        new = self.budget + mib * 1048576
        if mib <= 0 or new > self.maximum:
            raise ValueError("KV grant exceeds the plan ceiling")
        self.budget = new

    def idle_bytes(self):
        return sum(buffer.size for buffer, _ in self.retired)

    @staticmethod
    def wait(pages, stream, *, read_only=False):
        if read_only:
            events = {page.last_write for page in pages if page.last_write is not None}
        else:
            events = {event for page in pages for event in page.uses()}
        for event in events:
            stream.wait_event(event)

    @staticmethod
    def record(pages, stream, *, read_only=False):
        if not pages:
            return
        event = stream.record_event()
        for page in pages:
            page.tensor.record_stream(stream)
            if read_only:
                page.readers[stream.cuda_stream] = event
            else:
                page.last_write = event
                page.readers.clear()

    def append(self, past, key, value, *, consume=False):
        # The default preserves the source for branching. A consuming caller owns the
        # logical table and forks it before handing another reader a persistent view.
        pages = list(past.pages)
        start = past.length % self.width
        stream = torch.cuda.current_stream(key.device)
        written = []
        read = []
        pos = 0
        extended = None
        try:
            while pos < key.shape[1]:
                old = pages.pop() if start else None
                extend = old is not None and consume and past.can_extend_tail()
                page = old if extend else self.acquire(key)
                written.append(page)
                if old is not None:
                    self.wait([old], stream, read_only=not extend)
                    if not extend:
                        read.append(old)
                        page.tensor[:, :, :start].copy_(old.tensor[:, :, :start])
                        if self.quantized:
                            page.buffer.scales[:, :, :start].copy_(old.buffer.scales[:, :, :start])
                        self.tail_copies += 1
                count = min(self.width - start, key.shape[1] - pos)
                for plane, source in enumerate((key,value)):
                    part = source[:,pos:pos+count]
                    if self.quantized:
                        values = part.float()
                        maximum = values.abs().amax(-1)
                        scale = torch.where(maximum > 0, maximum / 127., 1.)
                        part = (values / scale.unsqueeze(-1)).round().clamp(-127,127).to(torch.int8)
                        page.buffer.scales[plane,:,start:start+count].copy_(scale)
                    page.tensor[plane,:,start:start+count].copy_(part)
                if extend:
                    extended = page, start + count
                else:
                    page.written = start + count
                pages.append(page)
                pos += count
                start = 0
        finally:
            self.record(read, stream, read_only=True)
            self.record(written, stream)
        if extended is not None:
            page, end = extended
            page.written = end
            self.tail_extensions += 1
        return PageTable(tuple(pages), past.length + pos)

    @torch.inference_mode()
    def restore(self, key, value, device, transfers, scales=(), *, role="checkpoint_restore"):
        if self.quantized != (len(scales) == 2):
            raise ValueError("checkpoint scales disagree with KV page format")
        pages = []
        stream = torch.cuda.current_stream(device)
        try:
            for start in range(0, key.shape[1], self.width):
                page = self.acquire(key, stream.device)
                pages.append(page)
                end = min(start + self.width, key.shape[1])
                page.written = end - start
                for plane, tensor in enumerate((key, value)):
                    transfers.copy_into(page.tensor[plane, :, :end-start], tensor[:, start:end], role)
                for plane, tensor in enumerate(scales):
                    transfers.copy_into(page.buffer.scales[plane,:,:end-start], tensor[:,start:end], role)
        finally:
            self.record(pages, stream)
        return PageTable(tuple(pages), key.shape[1])

    def export_layout(self, table):
        first = table.pages[0].tensor
        _, heads, _, dim = first.shape
        layout = [(first.dtype, (heads, table.length, dim))] * 2
        if self.quantized:
            layout += [(torch.float32, (heads, table.length))] * 2
        return layout

    def export(self, table, transfers, *, role="checkpoint_export", destination=None):
        # Store only valid tokens in the portable, contiguous checkpoint layout.
        first = table.pages[0].tensor
        result = destination
        if result is None:
            result = [torch.empty(shape, dtype=dtype) for dtype, shape in self.export_layout(table)]
        stream = torch.cuda.current_stream(first.device)
        self.wait(table.pages, stream, read_only=True)
        try:
            for idx, page in enumerate(table.pages):
                start = idx * self.width
                end = min(start + self.width, table.length)
                for plane, dest in enumerate(result[:2]):
                    transfers.copy_into(dest[:, start:end], page.tensor[plane, :, :end-start], role)
                for plane, dest in enumerate(result[2:]):
                    transfers.copy_into(dest[:,start:end],page.buffer.scales[plane,:,:end-start],role)
        finally:
            self.record(table.pages, stream, read_only=True)
        return result

    def metrics(self):
        idle = self.idle_bytes()
        ready = self.releasable_bytes()
        return dict(allocated_bytes=self.allocated, unreferenced_bytes=idle,
                    releasable_bytes=ready, pending_device_bytes=idle-ready,
                    live_bytes=self.allocated-idle, budget_bytes=self.budget,
                    page_reuses=self.reuses, tail_copies=self.tail_copies, tail_extensions=self.tail_extensions)
