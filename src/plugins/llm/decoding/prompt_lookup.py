"""Optional greedy prompt lookup with per-request, incremental n-gram indexing."""

from plugins.llm.decoding.continuations import Continuations
from plugins.llm.decoding.linear import LinearDecoder


class LookupDecoder(LinearDecoder):
    source = 'lookup'
    free_draft = True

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


bind.requires_bound_target = True
