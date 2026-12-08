"""Package-local resumable text prefill for the frozen Qwen3.5 MTP replay."""

from time import perf_counter
from types import SimpleNamespace

import torch
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask

from runtime.cooperation import yield_requested
from .dense_verifier import CursorCache
from .qwen35_mtp import Decoder


class LayerPrefill(Decoder):
    def bind_stages(self, selected):
        provider = selected.get("prefill", {}).get("forward")
        if provider not in ("qwen35.layer-turn", "qwen35.setup-turn") or selected != {"prefill": {"forward": provider}}:
            raise ValueError("unsupported Qwen3.5 prefill provider")
        self.yield_after_setup = provider == "qwen35.setup-turn"
        self.step_with_budget = self.prefill_turn
        return selected

    def begin_prefill(self, ids):
        cache_type = CursorCache if self.resident else DynamicCache
        cache = cache_type(config=self.body.config)
        hidden = self.body.embed_tokens(ids)
        positions = torch.arange(ids.size(1), device=ids.device)[None]
        mask = create_causal_mask(config=self.body.config, inputs_embeds=hidden,
                                  attention_mask=None, past_key_values=cache, position_ids=positions)
        rotation = self.body.rotary_emb(hidden, positions[None].expand(3, -1, -1))
        return SimpleNamespace(cache=cache, hidden=hidden, positions=positions, mask=mask,
                               rotation=rotation, layer=0)

    @torch.inference_mode()
    def prefill_turn(self, state, budget_ms):
        if not hasattr(state, "draft_cache") or state.generated:
            return super().step_with_budget(state, budget_ms)
        start = perf_counter()
        cursor = getattr(state, "prefill_cursor", None)
        if cursor is None:
            cursor = state.prefill_cursor = self.begin_prefill(state.ids)
            if self.yield_after_setup and yield_requested():
                torch.cuda.current_stream(cursor.hidden.device).synchronize()
                state.prefill += perf_counter() - start
                return dict(phase="prefill_setup", next_phase="prefill_layers",
                            work=dict(unit="sessions", count=1))
        first = cursor.layer
        depth = self.body.config.num_hidden_layers
        while cursor.layer < depth:
            index = cursor.layer
            mask = cursor.mask if self.body.config.layer_types[index] == "full_attention" else None
            cursor.hidden = self.body.layers[index](
                cursor.hidden, position_embeddings=cursor.rotation, attention_mask=mask,
                position_ids=cursor.positions, past_key_values=cursor.cache, use_cache=True,
            )
            cursor.layer += 1
            if cursor.layer < depth and (cursor.layer - first) % self.group == 0:
                if yield_requested() or (budget_ms is not None and (perf_counter() - start) * 1000 >= budget_ms):
                    torch.cuda.current_stream(cursor.hidden.device).synchronize()
                    state.prefill += perf_counter() - start
                    return dict(phase="prefill_layers", next_phase="prefill_layers",
                                work=dict(unit="layers", count=cursor.layer - first))
        state.cache = cursor.cache
        state.verified_hidden = self.body.norm(cursor.hidden)
        del state.prefill_cursor
        state.anchor = self.lm_head(state.verified_hidden[:, -1:]).argmax(dim=-1)
        state.shifted = torch.cat((state.ids[:, 1:], state.anchor), dim=1)
        token = state.anchor.item()
        state.generated.append(token)
        state.prefill += perf_counter() - start
        report = dict(phase="prefill", work=dict(unit="tokens", count=state.lengths[0]))
        if state.limit == 1 or (state.task == "chat" and token == self.target.tokenizer.eos_token_id):
            if state.task == "chat":
                report["output"] = dict(token_ids=[token], text=self.target.tokenizer.decode(
                    [token], skip_special_tokens=True))
            else:
                report["output"] = dict(input_tokens=state.lengths, output_tokens=[1], token_ids=[[token]],
                                        prefill_s=state.prefill, decode_s=state.decode, cached_input_tokens=[0],
                                        vocab_sha256=self.target.vocab, proposed_tokens=0, accepted_tokens=0,
                                        verification_steps=0, verification_tokens=0)
        return report


def bind(target, context, options):
    runner = LayerPrefill(target, context, options)
    runner.group = options["layers_per_check"]
    if type(runner.group) is not int or runner.group < 1:
        raise ValueError("layers_per_check must be a positive integer")
    return runner
