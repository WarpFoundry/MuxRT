"""Incrementally index observed tokens for request-local speculative proposals."""


class Continuations:
    """Remember the first continuation of every observed suffix, longest match first."""

    def __init__(self, max_ngram, *, min_ngram=1):
        if not 1 <= min_ngram <= max_ngram:
            raise ValueError("expected positive n-gram bounds in ascending order")
        self.minimum = min_ngram
        self.tokens = []
        self.positions = [{} for _ in range(min_ngram, max_ngram + 1)]

    def extend(self, tokens):
        for token in tokens:
            start = len(self.tokens)
            for size, index in enumerate(self.positions, self.minimum):
                if size > start:
                    break
                index.setdefault(tuple(self.tokens[-size:]), start)
            self.tokens.append(token)

    def propose(self, width, stops, *, after=()):
        maximum = self.minimum + len(self.positions) - 1
        suffix = self.tokens[-maximum:] + list(after) if after else self.tokens
        largest = min(len(suffix), maximum)
        for size in range(largest, self.minimum - 1, -1):
            at = self.positions[size - self.minimum].get(tuple(suffix[-size:]))
            if at is not None:
                candidates = self.tokens[at:at + width]
                for i, token in enumerate(candidates):
                    if token in stops:
                        return candidates[:i]
                return candidates
        return []
