"""Optional greedy DFlash worker plugin. The draft network comes from z-lab/dflash."""

import json
from pathlib import Path
from types import SimpleNamespace
from runtime.cooperation import yield_requested
from runtime.extension import PlanInputMismatch
from time import perf_counter, perf_counter_ns


class AttentionCache:
    def __init__(self, config):
        from transformers import DynamicCache
        if any('attention' not in kind or 'linear' in kind for kind in getattr(config, 'layer_types', [])):
            raise ValueError('this hybrid target must provide open_speculative_cache()')
        self.cache = DynamicCache(config=config)
        self.cache.activate_past_recording()

    def begin(self):
        pass

    def commit(self, consumed, width):
        self.cache.crop(consumed - width)


class DenseDraftCache:
    """Per-session append buffer for a full-attention draft with speculative rollback."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.layers = {}
        self.lengths = {}

    def update(self, key, value, layer_idx, *args, **kwargs):
        if layer_idx not in self.layers:
            self.layers[layer_idx] = tuple(
                state.new_empty((*state.shape[:-2], self.capacity, state.shape[-1]))
                for state in (key, value)
            )
        start = self.lengths.get(layer_idx, 0)
        end = start + key.shape[-2]
        keys, values = self.layers[layer_idx]
        keys[..., start:end, :].copy_(key)
        values[..., start:end, :].copy_(value)
        self.lengths[layer_idx] = end
        return keys[..., :end, :], values[..., :end, :]

    def get_seq_length(self, layer_idx=0):
        return self.lengths.get(layer_idx, 0)

    def crop(self, delta):
        for layer_idx in self.lengths:
            self.lengths[layer_idx] += delta


class Session(SimpleNamespace):
    def close(self):
        release = getattr(getattr(self, 'target_cache', None), 'close', None)
        if release is not None:
            release()


class DFlash:
    def __init__(self, base, draft, width, rounds_per_step, min_width=None, sibling_count=0, continuation_length=0, buffered_draft_context=None):
        self.base = base
        self.target = base.speculative_target
        self.draft = draft
        self.width = width
        self.min_width = width if min_width is None else min_width
        self.rounds_per_step = rounds_per_step
        if not 2 <= self.min_width <= width <= draft.block_size or rounds_per_step < 1:
            raise ValueError('invalid draft width or rounds per scheduling step')
        self.buffered_draft_context = buffered_draft_context
        if buffered_draft_context is not None:
            if type(buffered_draft_context) is not int or buffered_draft_context < 1:
                raise ValueError("buffered DFlash drafts require a positive plan context")
            kinds = getattr(draft.config, "layer_types", None)
            if not kinds or any(kind != "full_attention" for kind in kinds):
                raise ValueError("buffered DFlash drafts require full-attention layers")
        self.parents = ()
        if sibling_count or continuation_length:
            from runtime.speculation import branch_layout
            nodes = sibling_count or continuation_length
            if (sibling_count and continuation_length) or not 0 < nodes < width or self.min_width != width:
                raise ValueError("DFlash alternatives require a fixed draft width and valid fork count")
            if continuation_length and not callable(getattr(draft, "propose_from_hidden", None)):
                raise ValueError("a draft continuation needs a path-conditioned proposer")
            lengths = (continuation_length,) if continuation_length else (1,) * sibling_count
            self.parents = branch_layout(width - 1, lengths)
        self.children = [[] for _ in self.parents]
        for node, parent in enumerate(self.parents[1:], 1):
            self.children[parent].append(node)
        self.plugin_warmups = {**getattr(base, 'plugin_warmups', {}), 'speculative_decoding': self.probe}

    def __getattr__(self, name):
        return getattr(self.base, name)

    def features(self, result, length):
        import torch
        return torch.cat([result.hidden_states[layer + 1][:, :length]
                          for layer in self.draft.target_layer_ids], dim=-1)

    def open(self, task, data):
        format_output = None
        if task != 'spec-generate':
            prepare = getattr(self.base, 'prepare_speculative_request', None)
            prepared = prepare(task, data) if prepare else None
            if prepared is None:
                if callable(getattr(self.base, 'open', None)):
                    return self.base.open(task, data)
                return Session(call=(task, data))
            data, format_output = prepared
        import torch
        from transformers import DynamicCache
        ids, cap = data['input_ids'], data['max_new_tokens']
        if (not isinstance(ids, list) or not ids or not all(type(i) is int for i in ids)
                or type(cap) is not int or cap < 1 or data.get('temperature', 0) != 0):
            raise ValueError('spec-generate requires a single token sequence, positive cap and greedy decoding')
        if self.buffered_draft_context is not None and len(ids) + cap > self.buffered_draft_context:
            raise PlanInputMismatch("request exceeds the buffered DFlash context")
        device = self.target.device
        verifier = getattr(self.base, 'open_dflash_verifier', None)
        factory = getattr(self.base, 'open_speculative_cache', None)
        tree = False
        if self.parents:
            target_cache = self.base.open_dflash_tree_verifier(self.draft.target_layer_ids, self.parents, len(ids) + cap)
            tree = target_cache is not None
        else:
            target_cache = verifier(self.draft.target_layer_ids, self.width, len(ids) + cap) if verifier else None
        if target_cache is None:
            target_cache = factory() if factory else AttentionCache(self.target.config.get_text_config())
        if self.min_width < self.width and getattr(target_cache, "fixed_width", False):
            close = getattr(target_cache, "close", None)
            if close is not None:
                close()
            raise ValueError("adaptive DFlash requires a verifier accepting variable proposal lengths")
        if self.buffered_draft_context is not None:
            draft_cache = DenseDraftCache(len(ids) + cap + self.width)
        else:
            draft_cache = DynamicCache(config=self.draft.config)
            draft_cache.activate_past_recording()
        stops = set(data.get('stop_ids', []))
        return Session(format_output=format_output, prompt=torch.tensor([ids], device=device), length=len(ids), cap=cap,
                               position=torch.arange(len(ids) + cap + self.width, device=device)[None],
                               out=torch.full((1, cap + self.width), self.draft.mask_token_id, device=device),
                               emitted=0, proposed=0, accepted=0, rounds=0, width=self.width,
                               stop=stops, tree=tree, sibling_hits=0, ended=False, measure_decode=data.get("measure_decode", False),
                               proposal_width=self.width, width_streak=0, last_round_s=0.,
                               target_cache=target_cache, draft_cache=draft_cache, features=None)

    def start(self, s):
        prefill = getattr(s.target_cache, 'prefill', None)
        if prefill is None:
            result = self.target(s.prompt, past_key_values=s.target_cache.cache, use_cache=True,
                                 position_ids=s.position[:, :s.length], logits_to_keep=1,
                                 output_hidden_states=True)
            s.out[:, :1] = result.logits[:, -1].argmax(-1)
            s.features = self.features(result, s.length)
        else:
            import torch
            token, taps = prefill(s.prompt)
            s.out[:, :1] = token
            s.features = torch.cat(taps, dim=-1)
        s.emitted = 1
        if s.stop:
            s.ended = int(s.out[0, 0]) in s.stop

    def last_token(self, s):
        # The final prediction depends only on the pending anchor. Keep the
        # verifier's usual tensor shape so BF16 kernel selection is unchanged.
        i = s.emitted - 1
        start = s.length + i
        width = s.width if getattr(s.target_cache, 'fixed_width', False) else 2
        ids = s.out[:, i:i + width]
        if s.tree:
            from torch.nn.functional import pad
            ids = pad(ids, (0, len(self.parents) - width))
        verify = getattr(s.target_cache, 'verify', None)
        if verify:
            prediction, _ = verify(ids)
            token = prediction[:, :1]
        else:
            s.target_cache.begin()
            result = self.target(ids, past_key_values=s.target_cache.cache, use_cache=True,
                                 position_ids=s.position[:, start:start + width])
            token = result.logits.argmax(-1)[:, :1]
        s.out[:, s.emitted:s.emitted + 1] = token
        s.emitted += 1
        s.rounds += 1

    def adjust_width(self, s, proposed, accepted):
        # Ignore truncated final blocks. Require two consecutive observations
        # before changing width so an isolated rejection cannot switch the plan.
        if self.min_width == self.width or proposed + 1 != s.proposal_width:
            return
        if 4 * accepted <= proposed and s.proposal_width > self.min_width:
            s.width_streak = min(0, s.width_streak) - 1
            if s.width_streak == -2:
                s.proposal_width = max(self.min_width, (s.proposal_width + 1) // 2)
                s.width_streak = 0
        elif accepted > 0 and accepted + 1 >= proposed and s.proposal_width < self.width:
            s.width_streak = max(0, s.width_streak) + 1
            if s.width_streak == 2:
                s.proposal_width = min(self.width, 2 * s.proposal_width)
                s.width_streak = 0
        else:
            s.width_streak = 0

    def verify_tree(self, s, anchor, best, alternate):
        import torch
        from runtime.speculation import greedy_tree_commit

        nodes = torch.cat((anchor, best, alternate), dim=1)
        prediction, taps = s.target_cache.verify(nodes)
        row = torch.cat((nodes, prediction), dim=1)[0].tolist()
        count = len(self.parents)
        emitted, path = greedy_tree_commit(row[:count], row[count:], self.children, s.cap - s.emitted, s.stop)
        terminal = next((i for i in self.children[path[-1]] if row[i] == emitted[-1]), None)
        s.accepted += len(path) - 1 + int(terminal is not None)
        s.sibling_hits += int(path[-1] >= self.width or (terminal is not None and terminal >= self.width))
        s.proposed += count - 1
        s.rounds += 1
        s.ended = emitted[-1] in s.stop
        indices = nodes.new_tensor(path)
        s.out[:, s.emitted:s.emitted + len(path)] = prediction.index_select(1, indices)
        s.emitted += len(path)
        if s.emitted < s.cap and not s.ended:
            s.target_cache.commit_tree(path)
            s.features = torch.cat(taps, dim=-1).index_select(1, indices)

    def proposals(self, hidden, anchor, previous, forks):
        proposer = getattr(self.draft, "propose_from_hidden", None)
        if proposer is not None:
            return proposer(hidden, anchor, previous, forks)
        head = getattr(self.draft, "proposal_output_head", None)
        if head is None:
            head = self.target.get_output_embeddings()
        logits = self.draft.compute_logits(hidden[:, 1:], head)
        refiner = getattr(self.draft, "refine_proposals", None)
        if refiner is not None:
            return refiner(hidden, logits, anchor, previous, forks)
        best = logits.argmax(-1)
        alternate = None
        if forks:
            rest = logits[:, :forks].clone()
            rest.scatter_(-1, best[:, :forks, None], float("-inf"))
            alternate = rest.argmax(-1)
        return best, alternate

    def round(self, s):
        import torch
        i = s.emitted - 1
        start = s.length + i
        # A graph-backed target may require a fixed width up to the final round.
        width = s.width if getattr(s.target_cache, 'fixed_width', False) else min(s.proposal_width, s.cap - i)
        # Draft adapters can remap both history IDs in place. Keep their input private
        # and always build the target verifier's block from the committed anchor.
        if i:
            window = s.out[:, i - 1:i + width].clone()
        else:
            window = torch.cat((s.prompt[:, -1:], s.out[:, :width]), dim=1)
        previous, ids = window.split((1, width), dim=1)
        embedding = self.target.get_input_embeddings()(ids)
        scale = self.draft.config.dflash_config.get('input_embedding_scale', 1.0)
        if scale != 1.0:
            embedding = embedding * scale
        hidden = self.draft(noise_embedding=embedding, target_hidden=s.features,
                            position_ids=s.position[:, start - s.features.shape[1]:start + width],
                            past_key_values=s.draft_cache, use_cache=True)
        s.draft_cache.crop(start - s.draft_cache.get_seq_length())
        forks = len(self.parents) - self.width if s.tree else 0
        best, alternate = self.proposals(hidden, ids[:, :1], previous, forks)
        anchor = s.out[:, i:i + 1]
        if s.tree:
            self.verify_tree(s, anchor, best, alternate)
            return
        ids = torch.cat((anchor, best), dim=1)
        verify = getattr(s.target_cache, 'verify', None)
        if verify:
            prediction, taps = verify(ids)
        else:
            s.target_cache.begin()
            result = self.target(ids, past_key_values=s.target_cache.cache, use_cache=True,
                                 position_ids=s.position[:, start:start + width], output_hidden_states=True)
            prediction = result.logits.argmax(-1)
        from runtime.speculation import greedy_commit
        pair = torch.cat((ids[:, 1:], prediction), dim=1)[0].tolist()
        emitted, accepted = greedy_commit(pair[:width-1], pair[width-1:], s.cap-s.emitted, s.stop)
        produced = len(emitted)
        s.ended = emitted[-1] in s.stop
        s.out[:, s.emitted:s.emitted + produced] = prediction[:, :produced]
        s.emitted += produced
        s.rounds += 1
        s.accepted += min(accepted, produced)
        s.proposed += width - 1
        if s.emitted < s.cap and not s.ended:
            s.target_cache.commit(produced, width)
            self.adjust_width(s, width - 1, accepted)
            # Concatenation copies borrowed graph taps before the next scheduler yield.
            s.features = (torch.cat([tap[:, :produced] for tap in taps], dim=-1) if verify
                          else self.features(result, produced))

    def step(self, session):
        return self.step_with_budget(session, None)

    def step_with_budget(self, session, budget_ms):
        import torch
        if not isinstance(session, Session):
            limited = getattr(self.base, 'step_with_budget', None)
            if budget_ms is not None and limited is not None:
                return limited(session, budget_ms)
            return self.base.step(session)
        if hasattr(session, 'call'):
            return dict(phase='forward', work=dict(unit='calls', count=1), output=self.base(*session.call))
        s = session
        before = s.emitted
        deadline = None if budget_ms is None else perf_counter() + budget_ms / 1000
        with torch.inference_mode():
            if not s.emitted:
                self.start(s)
                if s.measure_decode:
                    if self.target.device.type == 'cuda':
                        torch.cuda.synchronize(self.target.device)
                    s.decode_started_ns = perf_counter_ns()
            for _ in range(self.rounds_per_step):
                if s.emitted == s.cap or s.ended:
                    break
                if s.emitted > before and yield_requested():
                    break
                if deadline is not None:
                    started = perf_counter()
                    # Commit at least one unit of work, including a completed prefill.
                    # A subsequent verification cannot yield halfway through its target graph.
                    if s.emitted > before and started + s.last_round_s >= deadline:
                        break
                if s.cap - s.emitted == 1:
                    self.last_token(s)
                else:
                    self.round(s)
                if deadline is not None:
                    s.last_round_s = perf_counter() - started
        reply = dict(phase='speculative_decode', work=dict(unit='tokens', count=s.emitted-before))
        if s.emitted == s.cap or s.ended:
            output = dict(token_ids=s.out[0, :s.emitted].tolist(), accepted_tokens=s.accepted,
                                   proposed_tokens=s.proposed, verification_steps=s.rounds,
                                   verification_tokens=s.emitted-1)
            if s.tree:
                output['sibling_hits'] = s.sibling_hits
            if s.measure_decode:
                output['decode_started_ns'] = s.decode_started_ns
            reply['output'] = s.format_output(output) if s.format_output else output
        return reply

    def probe(self, config):
        s = self.open('spec-generate', config)
        if self.buffered_draft_context is not None:
            # Exercise the maximum storage allocation in the declared startup probe.
            s.draft_cache.capacity = self.buffered_draft_context + self.width
        try:
            while 'output' not in self.step(s):
                pass
        finally:
            s.close()
        if not s.proposed:
            raise RuntimeError('warmup did not verify any proposals')
        receipt = dict(ready=True, proposed_tokens=s.proposed, verification_steps=s.rounds)
        if self.buffered_draft_context is not None:
            receipt['draft_cache_positions'] = s.draft_cache.capacity
            receipt['draft_cache_bytes'] = sum(
                t.numel() * t.element_size() for bank in s.draft_cache.layers.values() for t in bank
            )
        return receipt


def bind(target, context, options):
    from dflash.model import DFlashDraftModel
    path = Path(context['root']) / options['draft_path']
    model = target.speculative_target
    if target.speculative_target_id != options['trained_for']:
        raise ValueError('DFlash draft was trained for a different target release')
    checkpoint = json.loads((path / 'config.json').read_text())
    expected = options.get("draft_architecture", "DFlashDraftModel")
    if checkpoint.get('architectures') != [expected]:
        raise ValueError(f'expected {expected} in the draft checkpoint')
    draft = DFlashDraftModel.from_pretrained(path, dtype=model.dtype, attn_implementation='sdpa', local_files_only=True)
    config = model.config.get_text_config()
    if (config.hidden_size != draft.config.hidden_size or config.vocab_size != draft.config.vocab_size
            or config.num_hidden_layers != draft.config.num_target_layers):
        raise ValueError('draft dimensions do not match target')
    draft = draft.to(model.device).eval()
    prepare = getattr(target, 'prepare_dflash_draft', None)
    if prepare is not None:
        prepare(draft)
    if options.get("proposal_refiner"):
        build = getattr(target, "build_dflash_proposer", None)
        if build is not None:
            draft.propose_from_hidden = build(draft, path, checkpoint, options)
        else:
            draft.refine_proposals = target.build_dflash_refiner(path, checkpoint, options)
    cache = options.get("draft_cache", "dynamic")
    if cache not in ("dynamic", "dense_buffer"):
        raise ValueError("unknown DFlash draft cache")
    context_limit = context["plan"].get("context", 0) if cache == "dense_buffer" else None
    return DFlash(target, draft, options.get('block_size', draft.block_size),
                  options.get('rounds_per_step', 4), options.get('min_block_size'), options.get('sibling_count', 0),
                  options.get('continuation_length', 0), context_limit)


bind.requires_bound_target = True
