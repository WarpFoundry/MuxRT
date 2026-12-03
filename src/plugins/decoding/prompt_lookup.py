"""Optional greedy prompt lookup with per-request, incremental n-gram indexing."""

from runtime.linear_speculation import LinearDecoder


class Continuations:
    """Remember the first continuation of every observed suffix, longest match first."""

    def __init__(self, max_ngram):
        self.tokens = []
        self.positions = [{} for _ in range(max_ngram)]

    def extend(self, tokens):
        for token in tokens:
            start = len(self.tokens)
            for size, index in enumerate(self.positions, 1):
                if size > start:
                    break
                index.setdefault(tuple(self.tokens[-size:]), start)
            self.tokens.append(token)

    def propose(self, width, stops):
        for size in range(min(len(self.tokens), len(self.positions)), 0, -1):
            at = self.positions[size - 1].get(tuple(self.tokens[-size:]))
            if at is not None:
                candidates = self.tokens[at:at + width]
                for i, token in enumerate(candidates):
                    if token in stops:
                        return candidates[:i]
                return candidates
        return []


class LookupDecoder(LinearDecoder):
    def __init__(self, target, options):
        super().__init__(target, options, getattr(target, 'open_lookup_verifier', None),
                         getattr(target, 'prepare_lookup_request', None))
        self.ngram = options.get('max_ngram', 2)
        if self.ngram < 1:
            raise ValueError('maximum n-gram size must be positive')

    def new_proposer(self):
        return Continuations(self.ngram)

    def probe(self, config):
        session = self.open('spec-generate', dict(input_ids=config['input_ids'], max_new_tokens=4))
        try:
            while 'output' not in self.step(session):
                pass
            if not session.proposed:
                raise ValueError('lookup warmup requires a repeated suffix with a continuation')
            return dict(ready=True, proposed_tokens=session.proposed)
        finally:
            session.close()


def bind(target, context, options):
    return LookupDecoder(target, options)
