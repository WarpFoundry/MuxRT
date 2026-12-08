"""Private, request-sized KV storage for full-attention speculative drafts."""


class DenseDraftCache:
    """Per-session append buffer for a full-attention draft with speculative rollback."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.layers = {}
        self.lengths = {}

    def update(self, key, value, layer_idx, *args, **kwargs):
        if layer_idx not in self.layers:
            self.layers[layer_idx] = tuple(
                state.new_empty((*state.shape[:-2], self.capacity, state.shape[-1]))
                for state in (key, value)
            )
        start = self.lengths.get(layer_idx, 0)
        end = start + key.shape[-2]
        keys, values = self.layers[layer_idx]
        keys[..., start:end, :].copy_(key)
        values[..., start:end, :].copy_(value)
        self.lengths[layer_idx] = end
        return keys[..., :end, :], values[..., :end, :]

    def get_seq_length(self, layer_idx=0):
        return self.lengths.get(layer_idx, 0)

    def crop(self, delta):
        for layer_idx in self.lengths:
            self.lengths[layer_idx] += delta


class DensePrefixCache(DenseDraftCache):
    """Keep an absolute prefix after a DSpark proposal."""

    def crop(self, length):
        for layer, current in self.lengths.items():
            self.lengths[layer] = min(current, length) if length >= 0 else max(0, current + length)
