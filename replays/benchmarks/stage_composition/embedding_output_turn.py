"""Offer a turn to a waiting peer once the embedding result is safe on the host."""

from contextlib import closing

from runtime.cooperation import yield_requested
from .embedding_row_turn import bind_prepared_inputs


def bind(backend, shape, minimum, encode, capture, *, prepare=None):
    bind_prepared_inputs(backend, shape, minimum, encode, capture, prepare=prepare)
    open_embedding = backend.openers["embedding"]

    def steps(data):
        with closing(open_embedding(data)) as source:
            for progress in source:
                if "output" in progress and yield_requested():
                    # The encoder has copied vectors into this session's Python lists.
                    ready = dict(progress, next_phase="embedding_delivery")
                    output = ready.pop("output")
                    yield ready
                    yield dict(phase="embedding_delivery", tokens=0, work=dict(unit="texts", count=0),
                               output=output)
                else:
                    yield progress

    backend.openers["embedding"] = steps
