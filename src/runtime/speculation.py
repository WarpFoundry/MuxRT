"""Greedy proposal verification for decoders with host-visible token IDs."""


from runtime.cooperation import yield_requested


def greedy_commit(proposed, target_tokens, remaining, stop_ids=()):
    """Return emitted IDs and the number of accepted draft tokens.

    target_tokens[i] is the target prediction following the first i proposals.
    The last prediction supplies a bonus token when every proposal matches.
    A device-fused verifier can apply the same rule without transferring logits.
    """
    if len(target_tokens) != len(proposed) + 1 or remaining < 0:
        raise ValueError("greedy verification needs one extra target prediction and a nonnegative limit")
    emitted = []
    accepted = 0
    for i in range(min(remaining, len(target_tokens))):
        token = target_tokens[i]
        emitted.append(token)
        if i == len(proposed) or token != proposed[i]:
            break
        accepted += 1
        if token in stop_ids:
            break
    return emitted, accepted


def decode_slice(advance, state, *, max_rounds, budget_ms=None):
    """Run consecutive homogeneous verifier rounds within one cooperative step.

    The caller guarantees that a running decode/verify phase has a stable work
    unit until completion. Prefill and any other phase return immediately.
    The scheduler sees one progress report and checks cancellation at the
    next step boundary. One round always runs, even for a zero budget.
    """
    if max_rounds < 1:
        raise ValueError('a decoding slice needs at least one round')
    if max_rounds == 1:
        return advance(state)

    from time import perf_counter

    started = perf_counter()
    deadline = None if budget_ms is None else started + budget_ms * 0.001
    result = advance(state)
    phase = result.get('phase')
    if phase not in ('decode', 'verify') or result.keys() != {'phase', 'work'}:
        return result
    unit = result['work']['unit']
    count = result['work']['count']
    for _ in range(1, max_rounds):
        if yield_requested():
            break
        if deadline is not None:
            now = perf_counter()
            if now + (now - started) >= deadline:
                break
            started = now
        result = advance(state)
        if result.get('phase') != phase or result['work']['unit'] != unit:
            raise ValueError('decoder changed phase or work unit within a granted slice')
        count += result['work']['count']
        if result.keys() != {'phase', 'work'}:
            break
    return dict(result, work=dict(result['work'], count=count))


def greedy_tree_commit(node_tokens, predictions, children, remaining, stops):
    """Return target emissions and the verified input nodes that produced them."""
    if remaining < 0:
        raise ValueError("negative tree emission limit")
    emitted, path = [], []
    node = 0
    while len(emitted) < remaining:
        path.append(node)
        token = predictions[node]
        emitted.append(token)
        if token in stops or len(emitted) == remaining:
            break
        match = next((child for child in children[node] if node_tokens[child] == token), None)
        if match is None:
            break
        node = match
    return emitted, path


def branch_layout(width, lengths):
    """Index a main draft and optional alternative chains branching from its prefixes."""
    if width < 1 or len(lengths) > width or not any(lengths):
        raise ValueError("a branch layout needs at least one alternative within the trained block")
    parents = [-1, *range(width)]
    for depth, length in enumerate(lengths):
        if not 0 <= length <= width - depth:
            raise ValueError("alternative continuation exceeds the trained prediction horizon")
        parent = depth
        for _ in range(length):
            parents.append(parent)
            parent = len(parents) - 1
    return tuple(parents)
