"""CUDA storage for KV pages. Page tables, reuse and budget live in runtime cache management
(``plugin_sdk.cache``); this module supplies the allocator, stream events and the copies."""
from dataclasses import dataclass

import torch

from plugin_sdk.cache import Page, PagePool, PageTable

__all__ = ["CudaPageAllocator", "KVPagePool", "Page", "PageBuffer", "PageSpec", "PageTable"]


@dataclass
class PageBuffer:
    data: torch.Tensor
    scales: torch.Tensor | None

    @property
    def size(self):
        return self.data.untyped_storage().nbytes()


@dataclass(frozen=True)
class PageSpec:
    shape: tuple
    device: torch.device
    dtype: torch.dtype
    size: int
    quantized: bool


class CudaPageAllocator:
    """``DeviceAllocator`` over the torch caching allocator and CUDA stream events."""

    @staticmethod
    def alloc(spec):
        if spec.quantized:
            _, heads, width, dim = spec.shape
            rows = 2 * heads * width
            storage = torch.empty(spec.size, device=spec.device, dtype=torch.int8)
            data = storage[:rows*dim].view(spec.shape)
            scales = storage[rows*dim:].view(torch.float32).view(2, heads, width)
            return PageBuffer(data, scales)
        return PageBuffer(torch.empty(spec.shape, device=spec.device, dtype=spec.dtype), None)

    @staticmethod
    def free(buffer):
        # Dropping the last reference returns the storage to the caching allocator.
        pass

    @staticmethod
    def nbytes(buffer):
        return buffer.size

    @staticmethod
    def fits(buffer, spec):
        tensor = buffer.data
        return tensor.shape == spec.shape and tensor.device == spec.device and tensor.dtype == spec.dtype

    @staticmethod
    def event_wait(events, buffer):
        stream = torch.cuda.current_stream(buffer.data.device)
        for event in events:
            stream.wait_event(event)
        return stream.record_event()

    @staticmethod
    def event_done(event):
        return event.query()


class KVPagePool(PagePool):
    def __init__(self, width, budget_bytes, kv_format="native"):
        super().__init__(width, budget_bytes, CudaPageAllocator(), layout=kv_format)
        if kv_format not in ("native","int8-token-head"):
            raise ValueError(f"unsupported KV page format {kv_format}")
        self.quantized = kv_format == "int8-token-head"
        self.tail_copies = 0
        self.tail_extensions = 0

    def acquire(self, template, device=None):
        heads, _, dim = template.shape
        device = torch.device(device) if device is not None else template.device
        shape = (2, heads, self.width, dim)
        rows = 2 * heads * self.width
        dtype = torch.int8 if self.quantized else template.dtype
        size = rows * (dim + 4 if self.quantized else dim * template.element_size())
        return self.take(PageSpec(torch.Size(shape), device, dtype, size, self.quantized), size)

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
        return dict(super().metrics(), tail_copies=self.tail_copies, tail_extensions=self.tail_extensions)
