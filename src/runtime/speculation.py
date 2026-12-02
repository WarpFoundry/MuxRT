"""Greedy linear verification for decoders with host-visible token IDs."""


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
