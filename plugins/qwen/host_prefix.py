"""CPU copies of complete Qwen prefix checkpoints belonging to a single worker."""

from runtime.host_image import HostImageLayout
from runtime.placement import storages


class PrefixCodec:
    def __init__(self, graph):
        self.graph = graph

    def layout(self, state):
        _, blocks, _ = state
        return HostImageLayout(
            self.graph.pages.export_layout(block)
            if self.graph.paged_layer(i)
            else [(tensor.dtype, tensor.shape) for tensor in block]
            for i, block in enumerate(blocks)
        )

    def to_host(self, state, layout):
        at, blocks, history = state
        host = layout.allocate()
        transfers = self.graph.transfers
        for i, (block, destination) in enumerate(zip(blocks, host)):
            if self.graph.paged_layer(i):
                self.graph.pages.export(
                    block, transfers, role="prefix_writeback", destination=destination
                )
            else:
                for tensor, view in zip(block, destination):
                    transfers.copy_into(view, tensor, "prefix_writeback")
        return (at, host, history), storages(t for block in host for t in block)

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
