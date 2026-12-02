"""Optional DSpark linear drafter for a target with a causal forward and HF cache ABI."""

from pathlib import Path

from runtime.speculation import greedy_commit


class DecodeSession:
    def __init__(self, steps):
        self.steps = steps

    def close(self):
        self.steps.close()


class DSpark:
    def __init__(self, target, draft, threshold):
        self.target = target
        self.decoder = target.speculative_target
        self.draft = draft
        self.threshold = threshold
        build_selector = getattr(target, "build_draft_selector", None)
        self.selector = build_selector(draft) if build_selector else None
        self.plugin_warmups = {**getattr(target, "plugin_warmups", {}), "speculative_decoding": self.probe}

    def open(self, task, payload):
        if task == "spec-generate":
            return DecodeSession(self.rounds(payload))
        if callable(getattr(self.target, "open", None)):
            return self.target.open(task, payload)
        return DecodeSession(self.forward(task, payload))

    def forward(self, task, payload):
        yield dict(phase="forward", work=dict(unit="calls", count=1), output=self.target(task, payload))

    def step(self, session):
        import torch

        if isinstance(session, DecodeSession):
            with torch.inference_mode():
                return next(session.steps)
        return self.target.step(session)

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

    def propose(self, masks, positions, draft_cache, features, start):
        from deepspec.eval.dspark.draft_ops import forward_dspark_draft_block

        hidden = forward_dspark_draft_block(
            self.draft, draft_input_ids=masks, position_ids=positions,
            past_key_values_draft=draft_cache, target_hidden_states=features,
            start=start, block_size=self.draft.block_size,
        )
        logits = self.draft.compute_logits(hidden)
        if self.selector is None:
            candidates, _ = self.draft.sample_draft_tokens(
                logits, first_prev_token_ids=masks[:, 0], temperature=0.0, hidden_states=hidden,
            )
        else:
            candidates = self.selector(logits, masks[:, 0], hidden)
        if self.threshold and self.draft.confidence_head is not None:
            import torch

            prev = torch.cat((masks[:, :1], candidates[:, :-1]), dim=1)
            confidences = self.draft.predict_confidence_step(hidden, prev_token_ids=prev)
            width = (confidences.float().flatten().sigmoid() >= self.threshold).int().cumprod(0).sum().item()
            candidates = candidates[:, :width]
        return candidates

    def rounds(self, payload):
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
        width = self.draft.block_size
        positions = torch.arange(len(ids) + cap + width + 1, device=device)[None, :]
        target_cache, draft_cache = DynamicCache(), DynamicCache()
        layers = self.draft.target_layer_ids
        prefill = self.decoder(input_ids=prompt, past_key_values=target_cache,
                               use_cache=True, output_hidden_states=True, logits_to_keep=1)
        current = prefill.logits[:, -1].argmax(-1, keepdim=True)
        tokens = [current.item()]
        features = extract_context_feature(prefill.hidden_states, layers)
        del prefill
        result = dict(token_ids=tokens, proposed_tokens=0, accepted_tokens=0,
                      verification_steps=0, verification_tokens=0)
        step = dict(phase="prefill", work=dict(unit="input_tokens", count=len(ids)))
        if len(tokens) == cap or tokens[-1] in stops:
            yield dict(step, output=result)
            return
        yield step
        start = len(ids)
        masks = torch.full((1, width), self.draft.mask_token_id, device=device, dtype=torch.long)
        while len(tokens) < cap:
            masks[:, :1] = current
            candidates = self.propose(masks, positions, draft_cache, features, start)
            candidates = candidates[:, :cap - len(tokens)]
            block = torch.cat((current, candidates), dim=1)
            verify = self.decoder(input_ids=block, position_ids=positions[:, start:start + block.shape[1]],
                                  past_key_values=target_cache, use_cache=True, output_hidden_states=True)
            choices = verify.logits.argmax(-1)
            # Move only token IDs across the device boundary, in a single transfer.
            host_ids = torch.cat((candidates, choices), dim=1)[0].tolist()
            count = candidates.shape[1]
            emitted, accepted = greedy_commit(host_ids[:count], host_ids[count:], cap - len(tokens), stops)
            tokens.extend(emitted)
            result["proposed_tokens"] += count
            result["accepted_tokens"] += accepted
            result["verification_steps"] += 1
            result["verification_tokens"] += len(emitted)
            step = dict(phase="verify", work=dict(unit="output_tokens", count=len(emitted)))
            if tokens[-1] in stops or len(tokens) == cap:
                yield dict(step, output=result)
                return
            current = choices[:, accepted:accepted + 1]
            start += len(emitted)
            target_cache.crop(start)
            features = extract_context_feature(verify.hidden_states, layers)[:, :len(emitted)]
            del verify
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
    return DSpark(target, draft, threshold)
