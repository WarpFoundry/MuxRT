"""One independently releasable anonymous mapping for an immutable tensor image."""

import mmap
from math import prod

import torch


class HostImageLayout:
    def __init__(self, groups):
        end = 0
        self.groups = []
        self.payload_bytes = 0
        for group in groups:
            views = []
            for dtype, shape in group:
                width = dtype.itemsize
                start = end + (-end % width)
                size = prod(shape) * width
                end = start + size
                views.append((start, end, dtype, shape))
                self.payload_bytes += size
            self.groups.append(views)
        self.allocation_bytes = end + (-end % mmap.PAGESIZE)

    def allocate(self):
        # Views share one storage and keep its mmap alive through the last tensor reference.
        if self.allocation_bytes:
            mapping = mmap.mmap(-1, self.allocation_bytes, flags=mmap.MAP_PRIVATE)
            arena = torch.frombuffer(mapping, dtype=torch.uint8)
        else:
            arena = torch.empty(0, dtype=torch.uint8)
        return [
            [
                arena[start:end].view(dtype).reshape(shape)
                for start, end, dtype, shape in group
            ]
            for group in self.groups
        ]
