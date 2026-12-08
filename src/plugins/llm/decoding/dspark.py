"""Optional DSpark drafter for a target with a causal forward and HF cache ABI."""

from pathlib import Path
from time import perf_counter_ns

from plugins.llm.decoding.verification import decode_slice, greedy_commit


def finish_at_anchor(verify_prefix, current, graph_width, result):
    """The target owns the last prediction. No draft state survives this turn."""
    predictions, _ = verify_prefix(current, graph_width)
    result["token_ids"].append(predictions[0, 0].item())
    result["verification_steps"] += 1
    result["verification_tokens"] += 1
    return dict(phase="verify", work=dict(unit="output_tokens", count=1), output=result)


class DecodeSession:
    def __init__(self, steps, format_output=None):
        self.steps = steps
        self.format_output = format_output

    def close(self):
        self.steps.close()


class DSpark:
    def __init__(self, target, draft, threshold, rounds_per_step=1, lookup_width=0, lookup_ngram=5, extension_width=0, side_branches=False, branch_lengths=None, proposal_horizon=None, *, context_limit=None):
        self.target = target
        self.new_draft_cache = getattr(target, "new_dspark_draft_cache", None)
        self.draft_context_limit = context_limit if self.new_draft_cache is not None else None
        if self.new_draft_cache is not None and (type(context_limit) is not int or context_limit < 1):
            raise ValueError("a bounded DSpark draft cache requires a positive plan context")
        self.decoder = target.speculative_target
        self.draft = draft
        self.threshold = threshold
        if rounds_per_step < 1:
            raise ValueError("a speculative step requires at least one round")
        if min(lookup_width, extension_width) < 0 or lookup_ngram < 1:
            raise ValueError("invalid DSpark history proposal limits")
        self.proposal_width = draft.block_size if proposal_horizon is None else proposal_horizon
        if type(self.proposal_width) is not int or self.proposal_width < draft.block_size:
            raise ValueError("proposal horizon must cover the trained draft block")
        if 0 < extension_width < self.proposal_width:
            raise ValueError("extension width must cover the trained draft block")
        self.lookup_width = lookup_width
        self.lookup_ngram = lookup_ngram
        self.extension_width = extension_width
        self.verify_width = max(self.proposal_width, extension_width)
        self.rounds_per_step = rounds_per_step
        build_selector = getattr(target, "build_draft_selector", None)
        self.selector = build_selector(draft) if build_selector else None
        self.tree_parents = ()
        if side_branches or branch_lengths:
            from plugins.llm.decoding.verification import branch_layout
            can_rank = any(callable(getattr(self.selector, op, None)) for op in ("top_two", "project_top_two"))
            if threshold or extension_width or lookup_width or not can_rank:
                raise ValueError("side branches require full learned proposals and a top-two selector")
            self.branch_lengths = tuple(branch_lengths) if branch_lengths else (1,) * self.proposal_width
            from plugins.llm.decoding.tree_rows import TreeRows
            self.tree_parents = branch_layout(self.proposal_width, self.branch_lengths)
            self.tree_rows = TreeRows(self.tree_parents, self.decoder.device)
            self.uniform_siblings = self.branch_lengths == (1,) * self.proposal_width
            self.tree_project = getattr(self.selector, "project_top_two", None)
        self.plugin_warmups = {**getattr(target, "plugin_warmups", {}), "speculative_decoding": self.probe}

    def open(self, task, payload):
        if task == "spec-generate":
            return self.open_decode(payload)
        prepare = getattr(self.target, "prepare_speculative_request", None)
        if prepare:
            prepared = prepare(task, payload)
            if prepared is not None:
                request, format_output = prepared
                return self.open_decode(request, format_output)
        if callable(getattr(self.target, "open", None)):
            return self.target.open(task, payload)
        return DecodeSession(self.forward(task, payload))

    def open_decode(self, payload, format_output=None):
        if (self.draft_context_limit is not None and
                len(payload["input_ids"]) + payload["max_new_tokens"] > self.draft_context_limit):
            from plugin_sdk.extension import PlanInputMismatch
            raise PlanInputMismatch("request exceeds the profiled DSpark draft cache context")
        return DecodeSession(self.rounds(payload), format_output)

    def forward(self, task, payload):
        yield dict(phase="forward", work=dict(unit="calls", count=1), output=self.target(task, payload))

    def step(self, session):
        return self.step_with_budget(session, None)

    def step_with_budget(self, session, budget_ms):
        import torch

        if isinstance(session, DecodeSession):
            with torch.inference_mode():
                reply = decode_slice(next, session.steps, max_rounds=self.rounds_per_step, budget_ms=budget_ms)
            if session.format_output is not None and "output" in reply:
                reply["output"] = session.format_output(reply["output"])
            return reply
        limited = getattr(self.target, "step_with_budget", None)
        return limited(session, budget_ms) if limited and budget_ms is not None else self.target.step(session)

    def fixed_warmup(self, plan):
        # Fill this profile's maximum input boundary and verify a real draft round.
        length = max(1, int(plan["context"]) - 3)
        return self.probe(dict(input_ids=[self.draft.mask_token_id] * length))

    def probe(self, config):
        session = self.open("spec-generate", dict(
            input_ids=config["input_ids"], max_new_tokens=3, stop_ids=[], temperature=0,
        ))
        try:
            while "output" not in (step := self.step(session)):
                pass
        finally:
            session.close()
        rounds = step["output"]["verification_steps"]
        return dict(ready=rounds > 0, verification_steps=rounds)

    def draft_hidden(self, masks, positions, draft_cache, features, start):
        from deepspec.eval.dspark.draft_ops import forward_dspark_draft_block
        if self.proposal_width > self.draft.block_size:
            import torch
            width = self.proposal_width
            trained = self.draft.block_size
            # Extra query positions can read the original block, while the
            # trained queries retain exactly their original bidirectional context.
            mask = torch.ones((1, 1, width, start + width), dtype=torch.bool, device=masks.device)
            mask[:, :, :trained, start + trained:] = False
            hidden = self.draft._forward_backbone(
                target_hidden_states=features, noise_embedding=self.draft.embed_tokens(masks),
                position_ids=positions[:, draft_cache.get_seq_length():start + width], attention_mask=mask,
                past_key_values=draft_cache, use_cache=True, is_causal=False,
            )
            draft_cache.crop(start)
            return hidden

        return forward_dspark_draft_block(
            self.draft, draft_input_ids=masks, position_ids=positions,
            past_key_values_draft=draft_cache, target_hidden_states=features,
            start=start, block_size=self.draft.block_size,
        )

    def draft_scores(self, masks, positions, draft_cache, features, start):
        hidden = self.draft_hidden(masks, positions, draft_cache, features, start)
        return hidden, self.draft.compute_logits(hidden)

    def propose(self, masks, positions, draft_cache, features, start):
        hidden, logits = self.draft_scores(masks, positions, draft_cache, features, start)
        if self.selector is None:
            candidates, _ = self.draft.sample_draft_tokens(
                logits, first_prev_token_ids=masks[:, 0], temperature=0.0, hidden_states=hidden,
            )
        else:
            candidates = self.selector(logits, masks[:, 0], hidden)
        width = None
        if self.threshold and self.draft.confidence_head is not None:
            import torch

            prev = torch.cat((masks[:, :1], candidates[:, :-1]), dim=1)
            confidences = self.draft.predict_confidence_step(hidden, prev_token_ids=prev)
            width = (confidences.float().flatten().sigmoid() >= self.threshold).int().cumprod(0).sum()
        return candidates, width

    def extend_proposal(self, candidates, confidence, history, remaining, stops):
        """Append an observed continuation after a still-unverified learned prefix."""
        import torch

        room = min(remaining, self.extension_width)
        if confidence is None:
            ids = candidates[0].tolist()[:room]
        else:
            values = torch.cat((candidates, confidence.view(1, 1)), dim=1)[0].tolist()
            ids = values[:min(room, values[-1])]
        extra = history.propose(room - len(ids), stops, after=ids) if 0 < len(ids) < room else []
        if extra:
            return candidates.new_tensor([ids + extra]), len(extra)
        return candidates[:, :len(ids)], 0

    def rounds(self, payload):
        factory = getattr(self.target, "open_dspark_verifier", None)
        verifier = None
        length = len(payload["input_ids"]) + payload["max_new_tokens"]
        layers = tuple(self.draft.target_layer_ids)
        if self.tree_parents:
            verifier = self.target.open_dspark_tree_verifier(layers, self.tree_parents, length)
        elif factory is not None:
            verifier = factory(layers, self.verify_width + 1, length)
        try:
            yield from self._rounds(payload, verifier)
        finally:
            if verifier is not None:
                verifier.close()

    def _rounds(self, payload, verifier):
        import torch
        from deepspec.modeling.dspark.common import extract_context_feature
        from transformers import DynamicCache

        cap = payload["max_new_tokens"]
        ids = payload["input_ids"]
        if payload.get("temperature", 0) != 0 or not ids or cap < 1:
            raise ValueError("DSpark requires greedy decoding, prompt tokens and a positive output cap")
        stops = set(payload.get("stop_ids", ()))
        device = self.decoder.device
        prompt = torch.tensor([ids], device=device)
        width = self.proposal_width
        target_cache = verifier.cache if verifier is not None else DynamicCache()
        layers = self.draft.target_layer_ids
        verify_prefix = getattr(verifier, "verify_prefix", None)
        target_only = cap == 2 and verify_prefix is not None
        prefill = self.decoder(input_ids=prompt, past_key_values=target_cache,
                               use_cache=True, output_hidden_states=cap > 1 and not target_only, logits_to_keep=1)
        current = prefill.logits[:, -1].argmax(-1, keepdim=True)
        tokens = [current.item()]
        decode_start = perf_counter_ns() if payload.get("measure_decode") else None
        result = dict(token_ids=tokens, proposed_tokens=0, accepted_tokens=0,
                      verification_steps=0, verification_tokens=0)
        if decode_start is not None:
            result["decode_started_ns"] = decode_start
        history = None
        if self.lookup_width or self.extension_width:
            result.update(lookup_rounds=0, lookup_proposed=0, lookup_accepted=0)
            if self.extension_width:
                result.update(extension_rounds=0, extension_proposed=0, extension_accepted=0)
        step = dict(phase="prefill", work=dict(unit="input_tokens", count=len(ids)))
        if len(tokens) == cap or tokens[-1] in stops:
            del prefill
            yield dict(step, output=result)
            return
        if target_only:
            del prefill
            yield step
            if self.tree_parents:
                result.update(self.tree_counters())
            graph_width = len(self.tree_parents) or self.verify_width + 1
            yield finish_at_anchor(verify_prefix, current, graph_width, result)
            return
        if self.lookup_width or self.extension_width:
            from plugins.llm.decoding.continuations import Continuations
            history = Continuations(self.lookup_ngram, min_ngram=self.lookup_ngram)
            history.extend(ids)
            history.extend(tokens)
        features = extract_context_feature(prefill.hidden_states, layers)
        del prefill
        yield step
        positions = torch.arange(len(ids) + cap + width + 1, device=device)[None, :]
        if self.new_draft_cache is None:
            draft_cache = DynamicCache()
        else:
            draft_cache = self.new_draft_cache(len(ids) + cap + width)
        start = len(ids)
        masks = torch.full((1, width), self.draft.mask_token_id, device=device, dtype=torch.long)
        if verifier is not None and self.tree_parents:
            rounds = self.tree_rounds(verifier, result, current, masks, positions, draft_cache,
                                     features, start, cap, stops)
            # The tree session owns these prompt features until its first proposal.
            del features
            yield from rounds
            return
        current = masks[:, :1].copy_(current)
        while len(tokens) < cap:
            remaining = cap - len(tokens)
            if remaining == 1 and verify_prefix is not None:
                yield finish_at_anchor(verify_prefix, current, self.verify_width + 1, result)
                return
            copied = []
            extra = 0
            if self.lookup_width:
                limit = min(remaining, self.lookup_width)
                if verifier is not None:
                    limit = min(limit, self.verify_width)
                copied = history.propose(limit, stops)
            if len(copied) >= min(width, remaining):
                candidates = torch.tensor([copied], device=device, dtype=torch.long)
                confident = None
                result["lookup_rounds"] += 1
            else:
                copied = []
                candidates, confident = self.propose(masks, positions, draft_cache, features, start)
                if self.extension_width:
                    candidates, extra = self.extend_proposal(candidates, confident, history, remaining, stops)
                    confident = None
            if verifier is None:
                count = min(confident.item() if confident is not None else candidates.shape[1], remaining)
                candidates = candidates[:, :count]
                block = torch.cat((current, candidates), dim=1)
                verify = self.decoder(input_ids=block, position_ids=positions[:, start:start + block.shape[1]],
                                      past_key_values=target_cache, use_cache=True, output_hidden_states=True)
                choices = verify.logits.argmax(-1)
            else:
                # The fixed causal graph can verify all positions before the host
                # needs the confidence prefix. Never commit beyond that prefix.
                block = torch.cat((current, candidates), dim=1)
                pad = self.verify_width + 1 - block.shape[1]
                if pad:
                    block = torch.nn.functional.pad(block, (0, pad))
                choices, taps = verifier.verify(block)
            parts = [candidates, choices]
            read_confidence = verifier is not None and confident is not None
            if read_confidence:
                parts.append(confident.view(1, 1))
            host_ids = torch.cat(parts, dim=1)[0].tolist()
            split = candidates.shape[1]
            count = min(host_ids[-1] if read_confidence else split, remaining)
            emitted, accepted = greedy_commit(host_ids[:count], host_ids[split:split + count + 1], remaining, stops)
            tokens.extend(emitted)
            if history is not None:
                history.extend(emitted)
            if copied:
                result["lookup_proposed"] += count
                result["lookup_accepted"] += accepted
            if extra:
                result["extension_rounds"] += 1
                result["extension_proposed"] += extra
                result["extension_accepted"] += max(0, accepted - (count - extra))
            result["proposed_tokens"] += count
            result["accepted_tokens"] += accepted
            result["verification_steps"] += 1
            result["verification_tokens"] += len(emitted)
            step = dict(phase="verify", work=dict(unit="output_tokens", count=len(emitted)))
            if tokens[-1] in stops or len(tokens) == cap:
                yield dict(step, output=result)
                return
            start += len(emitted)
            if verifier is None:
                target_cache.crop(start)
                latest = extract_context_feature(verify.hidden_states, layers)[:, :len(emitted)]
                del verify
            else:
                verifier.commit(len(emitted), self.verify_width + 1)
                latest = None
                if verify_prefix is None or len(tokens) + 1 < cap:
                    latest = torch.cat([tap[:, :len(emitted)] for tap in taps], dim=-1)
            # The mask row belongs to this session, while graph outputs may be reused.
            current.copy_(choices[:, accepted:accepted + 1])
            # A history proposal skips the learned draft. Supply every missed
            # target feature when the learned draft next advances its KV.
            features = torch.cat((features, latest), dim=1) if copied and latest is not None else latest
            yield step


    def tree_counters(self):
        return dict(tree_rounds=0, sibling_hits=0, branch_tokens=0,
                    fork_hits_by_depth=[0] * self.proposal_width)

    def propose_tree_nodes(self, current, masks, positions, cache, features, start):
        import torch

        if self.tree_project is None:
            _, logits = self.draft_scores(masks, positions, cache, features, start)
            candidates = self.selector.top_two(logits, current)
        else:
            hidden = self.draft_hidden(masks, positions, cache, features, start)
            logits, candidates = self.tree_project(hidden, current)
        if self.uniform_siblings:
            return torch.cat((current, candidates.reshape(1, -1)), dim=1)
        parts = [current, candidates[:1]]
        for depth, length in enumerate(self.branch_lengths):
            if length:
                alternate = candidates[1:, depth:depth + 1]
                parts.append(alternate)
                if length > 1:
                    parts.append(self.selector(logits[:, depth + 1:depth + length], alternate, None))
        return torch.cat(parts, dim=1)

    def tree_rounds(self, verifier, result, current, masks, positions, cache, features, start, cap, stops):
        import torch
        from plugins.llm.decoding.verification import greedy_tree_commit

        parents = self.tree_parents
        children = self.tree_rows.children
        width = self.proposal_width
        result.update(self.tree_counters())
        tokens = result["token_ids"]
        current = masks[:, :1].copy_(current)
        verify_prefix = getattr(verifier, "verify_prefix", None)
        while len(tokens) < cap:
            if len(tokens) + 1 == cap and verify_prefix is not None:
                yield finish_at_anchor(verify_prefix, current, len(parents), result)
                return
            nodes = self.propose_tree_nodes(current, masks, positions, cache, features, start)
            del features
            predictions, taps = verifier.verify(nodes)
            packed = torch.cat((nodes, predictions), dim=1)[0].tolist()
            emitted, path = greedy_tree_commit(packed[:len(parents)], packed[len(parents):],
                                               children, cap - len(tokens), stops)
            tokens.extend(emitted)
            result["tree_rounds"] += 1
            result["verification_steps"] += 1
            result["verification_tokens"] += len(emitted)
            # Count a terminal target token as accepted if it matched a child.
            last = path[-1]
            terminal = next((c for c in children[last] if packed[c] == emitted[-1]), None)
            alternatives = [node for node in path if node > width]
            if terminal is not None and terminal > width:
                alternatives.append(terminal)
            if alternatives:
                result["sibling_hits"] += 1
                result["branch_tokens"] += len(alternatives)
                result["fork_hits_by_depth"][parents[alternatives[0]]] += 1
            result["accepted_tokens"] += len(path) - 1 + int(terminal is not None)
            result["proposed_tokens"] += len(parents) - 1
            step = dict(phase="verify", work=dict(unit="output_tokens", count=len(emitted)))
            if tokens[-1] in stops or len(tokens) == cap:
                yield dict(step, output=result)
                return
            verifier.commit_tree(path)
            start += len(emitted)
            current.copy_(predictions[:, last:last + 1])
            if verify_prefix is None or len(tokens) + 1 < cap:
                features = self.tree_rows.features(taps, last)
            yield step


def bind(target, context, options):
    from deepspec.modeling.dspark.qwen3 import Qwen3DSparkModel

    threshold = float(options.get("confidence_threshold", 0.0))
    if not 0 <= threshold <= 1:
        raise ValueError("DSpark confidence_threshold must be between zero and one")
    decoder = target.speculative_target
    draft = Qwen3DSparkModel.from_pretrained(
        Path(context["root"]) / options["checkpoint"], dtype=decoder.dtype,
        local_files_only=True, attn_implementation="sdpa",
    ).to(decoder.device).eval()
    cfg = decoder.config
    if (cfg.model_type, cfg.num_hidden_layers, cfg.hidden_size, cfg.vocab_size) != (
            "qwen3", draft.config.num_target_layers, draft.config.hidden_size, draft.config.vocab_size):
        raise ValueError("incompatible DSpark checkpoint and target configuration")
    return DSpark(target, draft, threshold, int(options.get("rounds_per_step", 1)),
                  int(options.get("lookup_width", 0)), int(options.get("lookup_ngram", 5)),
                  int(options.get("extension_width", 0)), bool(options.get("side_branches", False)),
                  options.get("branch_lengths"), options.get("proposal_horizon"),
                  context_limit=context.get("plan", {}).get("context"))


bind.requires_bound_target = True
