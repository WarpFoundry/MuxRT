"""Optional greedy prompt lookup with per-request, incremental n-gram indexing."""

from runtime.speculation import decode_slice, greedy_commit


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


class DenseTarget:
    """Verify pending inputs and put the cache cursor just before the next anchor."""

    def __init__(self, model):
        from transformers import DynamicCache
        from transformers.cache_utils import DynamicLayer
        self.cache = DynamicCache(config=model.config.get_text_config())
        if not self.cache.layers or any(type(layer) is not DynamicLayer for layer in self.cache.layers):
            raise ValueError('a hybrid or windowed target must supply open_lookup_verifier')
        self.model = model

    def verify(self, pending, candidates):
        import torch
        inputs = torch.tensor([pending + candidates], device=self.model.device)
        result = self.model(inputs, past_key_values=self.cache, use_cache=True,
                            logits_to_keep=len(candidates) + 1)
        return result.logits[0].argmax(-1).tolist()

    def discard(self, count):
        if count:
            self.cache.crop(-count)


class LookupSession:
    def __init__(self, payload, decoder, format_output=None):
        self.format_output = format_output
        self.pending = payload['input_ids']
        self.limit = payload['max_new_tokens']
        if not self.pending or self.limit < 1 or payload.get('temperature', 0) != 0:
            raise ValueError('prompt lookup expects prompt IDs, greedy decoding and a positive output cap')
        self.stops = set(payload.get('stop_ids', ()))
        factory = getattr(decoder.target, 'open_lookup_verifier', None)
        self.verifier = factory() if factory else DenseTarget(decoder.target.speculative_target)
        self.lookup = Continuations(decoder.ngram)
        self.lookup.extend(self.pending)
        self.generated = []
        self.accepted = self.proposed = self.calls = 0

    def close(self):
        release = getattr(self.verifier, 'close', None)
        if release:
            release()


class LookupDecoder:
    def __init__(self, target, options):
        self.target = target
        self.width = options.get('draft_tokens', 4)
        self.ngram = options.get('max_ngram', 2)
        self.rounds = options.get('rounds_per_step', 1)
        if min(self.width, self.ngram, self.rounds) < 1:
            raise ValueError('lookup dimensions and scheduling rounds must be positive')
        self.plugin_warmups = {**getattr(target, 'plugin_warmups', {}), 'speculative_decoding': self.probe}

    def __getattr__(self, name):
        return getattr(self.target, name)

    def open(self, task, payload):
        if task == 'spec-generate':
            return LookupSession(payload, self)
        prepare = getattr(self.target, 'prepare_lookup_request', None)
        if prepare:
            request = prepare(task, payload)
            if request is not None:
                tokens, format_output = request
                return LookupSession(tokens, self, format_output)
        return self.target.open(task, payload)

    def _advance(self, s):
        first = not s.generated
        remaining = s.limit - len(s.generated)
        proposals = s.lookup.propose(min(self.width, remaining - 1), s.stops)
        choices = s.verifier.verify(s.pending, proposals)
        emitted, accepted = greedy_commit(proposals, choices, remaining, s.stops)
        s.lookup.extend(emitted)
        s.generated.extend(emitted)
        s.calls += 1
        s.accepted += accepted
        s.proposed += len(proposals)
        reply = dict(phase='prefill' if first else 'verify', work=dict(unit='output_tokens', count=len(emitted)))
        if len(s.generated) == s.limit or emitted[-1] in s.stops:
            output = dict(token_ids=s.generated, accepted_tokens=s.accepted, proposed_tokens=s.proposed,
                          verification_steps=s.calls, verification_tokens=len(s.generated))
            reply['output'] = s.format_output(output) if s.format_output else output
        else:
            s.verifier.discard(len(choices) - len(emitted))
            s.pending = emitted[-1:]
        return reply

    def step(self, state):
        return self.step_with_budget(state, None)

    def step_with_budget(self, state, budget_ms):
        if not isinstance(state, LookupSession):
            limited = getattr(self.target, 'step_with_budget', None)
            return limited(state, budget_ms) if budget_ms is not None and limited else self.target.step(state)
        import torch
        with torch.inference_mode():
            return decode_slice(self._advance, state, max_rounds=self.rounds, budget_ms=budget_ms)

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
