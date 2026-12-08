"""Supply one budgeted weight store to an opted-in CUDA model package."""

from plugins.devices.cuda.checkpoint_weights import CheckpointWeights


def load_context(plan):
    store = None

    def checkpoint_weights(sizes, materialize, *, max_live):
        nonlocal store
        if store is not None:
            raise ValueError("checkpoint weight budget already bound")
        store = CheckpointWeights.from_plan(plan, sizes, materialize, max_live)
        return store

    return {"checkpoint_weights": checkpoint_weights}
