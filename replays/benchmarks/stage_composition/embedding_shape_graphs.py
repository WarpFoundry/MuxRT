"""Bind an encoder release's declared capture shapes before the first request."""


def validated_shapes(shapes, max_rows, max_tokens):
    # Validate all declarations before allocating the first graph.
    sizes = []
    for rows, tokens in shapes:
        if (type(rows) is not int or type(tokens) is not int
                or not 1 <= rows <= max_rows or not 1 <= tokens <= max_tokens):
            raise ValueError("capture shape exceeds the embedding input envelope")
        sizes.append((rows, tokens))
    return list(dict.fromkeys(sizes))


def bind(backend, shapes, capture, encode, fallback, max_rows, max_tokens):
    sizes = validated_shapes(shapes, max_rows, max_tokens)
    ordered = sorted(sizes, key=lambda shape: (shape[0] * shape[1], *shape))
    graphs = [(rows, tokens, capture(backend, rows, tokens, encode)) for rows, tokens in ordered]

    def forward(ids, types, mask):
        rows, tokens = ids.shape
        for capacity, length, replay in graphs:
            if rows <= capacity and tokens <= length:
                return replay(ids, types, mask)
        return fallback(ids, types, mask)

    return forward


def bind_exact(backend, shapes, capture, encode, fallback, max_rows, max_tokens):
    """Keep the original padding envelope and capture new unpadded shapes only."""
    base, *extra = validated_shapes(shapes, max_rows, max_tokens)
    base_rows, base_tokens = base
    original = capture(backend, *base, encode)
    exact = {(rows, tokens): capture(backend, rows, tokens, encode) for rows, tokens in extra
             if rows > base_rows or tokens > base_tokens}

    def forward(ids, types, mask):
        rows, tokens = ids.shape
        if rows <= base_rows and tokens <= base_tokens:
            return original(ids, types, mask)
        return exact.get((rows, tokens), fallback)(ids, types, mask)

    return forward
