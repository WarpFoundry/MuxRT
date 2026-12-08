"""Greedy proposal verification for decoders with host-visible token IDs."""


from plugin_sdk.cooperation import run_slice


def greedy_commit(proposed, target_tokens, remaining, stop_ids=()):
    """Return emitted IDs and the number of accepted draft tokens.

    target_tokens[i] is the target prediction following the first i proposals.
    The last prediction supplies a bonus token when every proposal matches.
    A device-fused verifier can apply the same rule without transferring logits.
    """
    if len(target_tokens) != len(proposed) + 1 or remaining < 0:
        raise ValueError("greedy verification needs one extra target prediction and a nonnegative limit")
    if not remaining:
        return [], 0
    emitted = []
    for expected, token in zip(proposed, target_tokens):
        emitted.append(token)
        if token != expected:
            return emitted, len(emitted) - 1
        if len(emitted) == remaining or token in stop_ids:
            return emitted, len(emitted)
    emitted.append(target_tokens[-1])
    return emitted, len(proposed)


def decode_slice(advance, state, *, max_rounds, budget_ms=None):
    """Combine plain decode or verification reports using the ABI 1 turn policy."""
    return run_slice(advance, state, phases=("decode", "verify"), max_steps=max_rounds,
                     budget_ms=budget_ms)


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
        for child in children[node]:
            if node_tokens[child] == token:
                node = child
                break
        else:
            break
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
