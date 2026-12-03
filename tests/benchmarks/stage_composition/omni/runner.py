"""Optional Qwen2.5-Omni Thinker qualification package for audio/image inputs and text output."""

import base64
from types import SimpleNamespace

import numpy as np
import torch
from transformers import (
    Qwen2_5OmniProcessor,
    Qwen2_5OmniThinkerForConditionalGeneration,
)


MAX_OUTPUT_TOKENS = 32


class Thinker:
    def __init__(self, checkpoint):
        self.processor = Qwen2_5OmniProcessor.from_pretrained(
            checkpoint, local_files_only=True
        )
        self.model = (
            Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                checkpoint,
                dtype=torch.bfloat16,
                local_files_only=True,
                attn_implementation="sdpa",
            )
            .eval()
            .to("cuda")
        )

    def bind_stages(self, selected):
        providers = {
            "audio": ("thinker.audio", self.model.get_audio_features),
            "vision": ("thinker.vision", self.model.get_image_features),
            "text": ("thinker.causal", self.model.model),
        }
        self.forward = {}
        self.decode = self.model.model
        confirmed = {}
        for stage, slots in selected.items():
            name, fn = providers[stage]
            if stage == "text" and slots.get("decode") == "thinker.text-axis":
                from .text_attention import bind_text_attention
                self.decode = bind_text_attention(fn)
                slots = {key: value for key, value in slots.items() if key != "decode"}
            if stage == "text" and slots == {"forward": name, "turn": "thinker.greedy-four"}:
                self.enable_text_turns()
            elif slots != {"forward": name}:
                raise ValueError(f"unsupported {stage} implementation")
            self.forward[stage] = fn
            confirmed[stage] = dict(selected[stage])
        return confirmed

    def enable_text_turns(self):
        from runtime.speculation import decode_slice

        single = self.step

        def advance(state):
            result = single(state)
            if result["phase"] == "decode" and result.get("next_phase") == "decode":
                del result["next_phase"]
            return result

        def step(state, budget_ms=None):
            result = decode_slice(advance, state, max_rounds=4, budget_ms=budget_ms)
            if result["phase"] == "decode" and "output" not in result:
                result["next_phase"] = "decode"
            return result

        self.step = self.step_with_budget = step

    def open(self, task, data):
        content = []
        media = {}
        if "pcm" in data:
            pcm = np.frombuffer(
                base64.b64decode(data["pcm"], validate=True), dtype="<i2"
            )
            if not 160 <= len(pcm) <= 64000:
                raise ValueError("expected 10 ms to 4 s of 16 kHz mono audio")
            media["audio"] = [pcm.astype(np.float32) / 32768]
            content.append({"type": "audio"})
        if "rgb" in data:
            image = np.frombuffer(
                base64.b64decode(data["rgb"], validate=True), dtype=np.uint8
            )
            media["images"] = [image.reshape(112, 112, 3).copy()]
            content.append({"type": "image"})
        text = data["text"]
        if not media or not 0 < len(text) <= 64:
            raise ValueError("expected media and up to 64 characters of text")
        content.append({"type": "text", "text": text})
        rendered = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=False,
        )
        batch = self.processor(
            text=rendered, padding=True, return_tensors="pt", **media
        ).to("cuda")
        phases = []
        if "audio" in media:
            phases.append("audio")
        if "images" in media:
            phases.append("vision")
        phases.append("prefill")
        return SimpleNamespace(
            task=task,
            batch=batch,
            phases=iter(phases),
            cache=None,
            embeddings=None,
            tokens=[],
            input_length=batch.input_ids.shape[1],
        )

    def output(self, ids):
        return {
            "token_ids": ids,
            "text": self.processor.tokenizer.decode(ids, skip_special_tokens=True),
        }

    @torch.inference_mode()
    def step(self, state):
        b = state.batch
        if state.task == "reference":
            ids = self.model.generate(
                **b,
                do_sample=False,
                max_new_tokens=MAX_OUTPUT_TOKENS,
                eos_token_id=self.processor.tokenizer.eos_token_id,
            )
            return {
                "phase": "generate",
                "output": self.output(ids[0, b.input_ids.shape[1] :].tolist()),
            }
        phase = next(state.phases, "decode")
        if phase != "decode" and state.embeddings is None:
            state.embeddings = self.model.get_input_embeddings()(b.input_ids)
        if phase in ("audio", "vision"):
            if phase == "audio":
                features = self.forward[phase](
                    b.input_features,
                    feature_attention_mask=b.feature_attention_mask,
                    return_dict=True,
                ).last_hidden_state
                token = self.model.config.audio_token_id
            else:
                features = self.forward[phase](
                    b.pixel_values, b.image_grid_thw, return_dict=True
                ).pooler_output
                token = self.model.config.image_token_id
            mask = (b.input_ids == token).unsqueeze(-1)
            state.embeddings.masked_scatter_(mask, features.to(state.embeddings.dtype))
            torch.cuda.current_stream().synchronize()
            return {"phase": phase, "work": {"unit": "encodings", "count": 1}}
        if phase == "prefill":
            lengths = (
                b.feature_attention_mask.sum(-1)
                if "feature_attention_mask" in b
                else None
            )
            positions, delta = self.model.get_rope_index(
                b.input_ids,
                b.get("image_grid_thw"),
                None,
                b.attention_mask,
                False,
                lengths,
                None,
            )
            state.next_position = delta + b.input_ids.shape[1]
            embeddings = state.embeddings
            state.embeddings = None
            state.batch = None
        else:
            positions = state.next_position.view(1, 1, 1).expand(3, -1, -1)
            state.next_position = state.next_position + 1
            embeddings = self.model.get_input_embeddings()(state.next_token)
        forward = self.decode if phase == "decode" else self.forward["text"]
        out = forward(
            inputs_embeds=embeddings,
            position_ids=positions,
            past_key_values=state.cache,
            use_cache=True,
            return_dict=True,
        )
        state.cache = out.past_key_values
        state.next_token = self.model.lm_head(out.last_hidden_state[:, -1:]).argmax(
            dim=-1
        )
        token = state.next_token.item()
        state.tokens.append(token)
        report = {
            "phase": phase,
            "work": {
                "unit": "tokens",
                "count": state.input_length if phase == "prefill" else 1,
            },
        }
        if (
            token == self.processor.tokenizer.eos_token_id
            or len(state.tokens) == MAX_OUTPUT_TOKENS
        ):
            report["output"] = self.output(state.tokens)
        else:
            report["next_phase"] = "decode"
        return report

    def fixed_warmup(self, plan):
        data = dict(
            text="Describe this image and sound.",
            pcm=base64.b64encode(bytes(128000)),
            rgb=base64.b64encode(bytes(112 * 112 * 3)),
        )
        state = self.open("respond", data)
        while "output" not in self.step(state):
            pass
        return {
            "audio_samples": 64000,
            "image_pixels": 112 * 112,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
        }


def load(context):
    return Thinker(context["root"] / "checkpoint")
