"""Cooperative greedy verification for independent linear proposal plugins."""
from contextlib import nullcontext

from plugin_sdk.speculation import ConfirmedCursor, SpecBudget, commit_receipt
from plugins.llm.decoding.verification import decode_slice, greedy_commit


class DenseTarget:
    """Verify pending inputs and put the cache cursor just before the next anchor."""

    def __init__(self, model):
        from transformers import DynamicCache
        from transformers.cache_utils import DynamicLayer
        self.cache = DynamicCache(config=model.config.get_text_config())
        if not self.cache.layers or any(type(layer) is not DynamicLayer for layer in self.cache.layers):
            raise ValueError('the package must supply a verifier for hybrid or windowed target state')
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


class LinearSession:
    def __init__(self, payload, decoder, format_output=None):
        self.format_output = format_output
        self.pending = payload['input_ids']
        self.limit = payload['max_new_tokens']
        if not self.pending or self.limit < 1 or payload.get('temperature', 0) != 0:
            raise ValueError('linear speculation expects prompt IDs, greedy decoding and a positive output cap')
        self.stops = set(payload.get('stop_ids', ()))
        factory = decoder.verifier_factory
        self.verifier = factory() if factory else DenseTarget(decoder.target.speculative_target)
        self.proposer = decoder.new_proposer()
        self.proposer.extend(self.pending)
        self.generated = []
        self.accepted = self.proposed = self.calls = 0
        # The session advances only to positions a verification receipt confirmed.
        self.cursor = ConfirmedCursor(0)
        self.receipts = []
        self.budget = decoder.budget

    def close(self):
        if self.budget is not None:
            self.budget.forget(self)
        for component in (self.verifier, self.proposer):
            release = getattr(component, 'close', None)
            if release:
                release()


class LinearDecoder:
    def __init__(self, target, options, verifier_factory=None, prepare=None):
        try:
            from torch import inference_mode
        except ModuleNotFoundError as error:
            if error.name != "torch":
                raise
            inference_mode = nullcontext
        self.inference_mode = inference_mode
        self.target = target
        self.width = options.get('draft_tokens', 4)
        self.verifier_factory = verifier_factory
        self.prepare = prepare
        self.rounds = options.get('rounds_per_step', 1)
        if min(self.width, self.rounds) < 1:
            raise ValueError('draft width and scheduling rounds must be positive')
        # Off by default: with ``adaptive_draft`` each session's width follows its receipts,
        # within ``draft_budget`` tokens per scheduler step (one width per round by default).
        self.budget = None
        if options.get('adaptive_draft'):
            self.budget = SpecBudget(options.get('draft_budget', self.width * self.rounds),
                                     self.width, options.get('min_draft_tokens', 1))
        self.plugin_warmups = {**getattr(target, 'plugin_warmups', {}), 'speculative_decoding': self.probe}

    def __getattr__(self, name):
        return getattr(self.target, name)

    def open(self, task, payload):
        if task == 'spec-generate':
            return LinearSession(payload, self)
        if self.prepare:
            request = self.prepare(task, payload)
            if request is not None:
                tokens, format_output = request
                return LinearSession(tokens, self, format_output)
        return self.target.open(task, payload)

    def _advance(self, s):
        first = not s.generated
        remaining = s.limit - len(s.generated)
        wanted = min(self.width, remaining - 1)
        grant = s.budget.grant(s, wanted) if s.budget is not None and wanted > 0 else None
        proposals = s.proposer.propose(grant.width if grant else wanted, s.stops)
        choices = s.verifier.verify(s.pending, proposals)
        emitted, accepted = greedy_commit(proposals, choices, remaining, s.stops)
        receipt = commit_receipt(s.cursor.position, proposals, emitted, accepted)
        s.cursor.advance(receipt)
        s.receipts.append(receipt)
        if grant is not None:
            s.budget.settle(grant, receipt)
        s.proposer.extend(emitted)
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
        if not isinstance(state, LinearSession):
            limited = getattr(self.target, 'step_with_budget', None)
            return limited(state, budget_ms) if budget_ms is not None and limited else self.target.step(state)
        if self.budget is not None:
            self.budget.begin_step()
        with self.inference_mode():
            return decode_slice(self._advance, state, max_rounds=self.rounds, budget_ms=budget_ms)
