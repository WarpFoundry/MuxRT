"""An embedding package can yield between independent rows of a long request."""

from runtime.cooperation import yield_requested


def bind_rows(backend, shape, minimum, encode, capture, *, prepare=None, yield_after_prepare=False, all_shapes=False):
    model = backend.model
    width, length = shape
    if not 1 <= width <= 8 or not 1 <= length <= model.limit:
        raise ValueError("row graph exceeds the embedding request envelope")

    def cls(ids, types, mask):
        return encode(ids, types, mask, cls_only=True)

    rows_graph = capture(backend, width, length, cls)
    original = backend.openers["embedding"]

    if prepare is None:
        def prepare(texts):
            batch = model.tokenizer(texts, padding=True, return_tensors="pt")
            return batch.input_ids, batch.token_type_ids, batch.attention_mask

    def steps(data):
        texts = model.texts(data)
        short = len(texts) * length < minimum
        if short and not all_shapes:
            yield from original(data)
            return
        tokenizer = model.prepare_inputs if short else prepare
        ids, types, mask = tokenizer(texts)
        if ids.shape[1] > model.limit:
            raise ValueError("text exceeds model context")
        counts = mask.sum(dim=1).tolist()
        row_graph = not short and ids.shape[1] <= length and ids.numel() >= minimum
        if yield_after_prepare and (all_shapes or row_graph) and yield_requested():
            yield dict(phase="embedding_prepare", next_phase="embedding", tokens=0,
                       work=dict(unit="texts", count=0))
        if not row_graph:
            vectors = model.encode_inputs(ids, types, mask).tolist()
            count = sum(counts)
            result = dict(phase="embedding", tokens=count, work=dict(unit="texts", count=len(texts)),
                          output=model.output(data, vectors, count))
            if short:
                result["telemetry"] = dict(samples=len(texts))
            yield result
            return
        vectors = []
        reported = 0
        for begin in range(0, len(texts), width):
            end = min(begin + width, len(texts))
            # Host-owned results survive another session replaying the same graph.
            vectors.extend(rows_graph(ids[begin:end], types[begin:end], mask[begin:end]).tolist())
            progress = dict(phase="embedding", tokens=sum(counts[reported:end]),
                            work=dict(unit="texts", count=end-reported))
            if end == len(texts):
                yield dict(progress, output=model.output(data, vectors, sum(counts)))
            elif yield_requested():
                yield dict(progress, next_phase="embedding")
                reported = end

    backend.openers["embedding"] = steps


def bind_prepared_inputs(backend, shape, minimum, encode, capture, *, prepare=None):
    """Offer a scheduling boundary after tokenization on every supported input shape."""
    bind_rows(backend, shape, minimum, encode, capture, prepare=prepare,
              yield_after_prepare=True, all_shapes=True)
