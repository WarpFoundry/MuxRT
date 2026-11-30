"""CPU copies of complete Qwen prefix checkpoints belonging to a single worker."""

from math import prod


class PrefixCodec:
    def __init__(self, graph):
        self.graph = graph

    def payload_bytes(self, state):
        _, blocks, _ = state
        pages = self.graph.pages
        size = 0
        for i, block in enumerate(blocks):
            if self.graph.paged_layer(i):
                size += sum(
                    dtype.itemsize * prod(shape)
                    for dtype, shape in pages.export_layout(block)
                )
            else:
                size += sum(t.numel() * t.element_size() for t in block)
        return size

    def to_host(self, state):
        at, blocks, history = state
        pages = self.graph.pages
        transfers = self.graph.transfers
        host = []
        for i, block in enumerate(blocks):
            if self.graph.paged_layer(i):
                host.append(pages.export(block, transfers, role="prefix_writeback"))
            else:
                host.append(
                    [
                        transfers.move(t, "cpu", "prefix_writeback", dense_copy=True)
                        for t in block
                    ]
                )
        return (at, host, history), (t for block in host for t in block)

    def restore_limit(self, limit):
        pages = self.graph.pages
        group = sum(self.graph.layer_page_bytes.values())
        if not group:
            return limit
        free = pages.budget - pages.allocated + pages.releasable_bytes()
        return min(limit, free // group * pages.width)

    def from_host(self, state):
        at, blocks, history = state
        pages = self.graph.pages
        transfers = self.graph.transfers
        restored = []
        for i, block in enumerate(blocks):
            device = self.graph.placement[i]
            if self.graph.paged_layer(i):
                key, value, *scales = block
                restored.append(
                    pages.restore(
                        key, value, device, transfers, scales, role="prefix_restore"
                    )
                )
            else:
                restored.append(
                    [transfers.move(t, device, "prefix_restore") for t in block]
                )
        return at, restored, history
