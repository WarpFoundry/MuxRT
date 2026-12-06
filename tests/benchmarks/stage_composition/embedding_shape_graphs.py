"""Bind an encoder release's declared capture shapes before the first request."""


def bind(backend, shapes, capture, encode, fallback, max_rows, max_tokens):
    # Validate the complete list before capturing or allocating model buffers.
    unique = set()
    for rows, tokens in shapes:
        if (type(rows) is not int or type(tokens) is not int
                or not 1 <= rows <= max_rows or not 1 <= tokens <= max_tokens):
            raise ValueError("capture shape exceeds the embedding input envelope")
        unique.add((rows, tokens))

    ordered = sorted(unique, key=lambda shape: (shape[0] * shape[1], *shape))
    graphs = [(rows, tokens, capture(backend, rows, tokens, encode)) for rows, tokens in ordered]

    def forward(ids, types, mask):
        rows, tokens = ids.shape
        for capacity, length, replay in graphs:
            if rows <= capacity and tokens <= length:
                return replay(ids, types, mask)
        return fallback(ids, types, mask)

    return forward
