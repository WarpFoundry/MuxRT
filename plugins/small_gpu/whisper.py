"""Whisper Tiny multilingual encoder and incremental greedy decoder on one GPU."""
import base64
import json

import numpy as np
import torch
import torch.nn.functional as F
from transformers import WhisperFeatureExtractor, WhisperTokenizerFast


class Transcriber:
    task = "asr"
    next_phase = "asr_decode"

    def __init__(self, root, weights, transfers):
        self.transfers = transfers
        config = json.loads((root / "config.json").read_text())
        self.gen = json.loads((root / "generation_config.json").read_text())
        self.encoder_layers = config["encoder_layers"]
        self.decoder_layers = config["decoder_layers"]
        self.encoder_heads = config["encoder_attention_heads"]
        self.decoder_heads = config["decoder_attention_heads"]
        self.max_target = config["max_target_positions"]
        self.features = WhisperFeatureExtractor.from_pretrained(root, local_files_only=True)
        self.tokenizer = WhisperTokenizerFast.from_pretrained(root, local_files_only=True)
        self.w = {key.removeprefix("model."): value for key, value in weights.items()}

    def norm(self, x, name):
        return F.layer_norm(x, (x.shape[-1],), self.w[name+".weight"], self.w[name+".bias"])

    def linear(self, x, name):
        return F.linear(x, self.w[name+".weight"], self.w.get(name+".bias"))

    def heads(self, x, count):
        return x.unflatten(-1, (count, -1)).transpose(1, 2)

    def keys_values(self, x, name, heads):
        return (self.heads(self.linear(x, name+".k_proj"), heads),
                self.heads(self.linear(x, name+".v_proj"), heads))

    def attention(self, x, kv, name, heads, causal=False):
        query = self.heads(self.linear(x, name+".q_proj"), heads)
        values = F.scaled_dot_product_attention(query, *kv, is_causal=causal)
        return self.linear(values.transpose(1, 2).flatten(2), name+".out_proj")

    def feed_forward(self, x, prefix):
        hidden = self.norm(x, prefix+"final_layer_norm")
        return x + self.linear(F.gelu(self.linear(hidden, prefix+"fc1")), prefix+"fc2")

    def encode(self, x):
        for n, stride in (("encoder.conv1", 1), ("encoder.conv2", 2)):
            x = F.gelu(F.conv1d(x, self.w[n+".weight"], self.w[n+".bias"], stride=stride, padding=1))
        x = x.transpose(1, 2) + self.w["encoder.embed_positions.weight"]
        for i in range(self.encoder_layers):
            prefix = f"encoder.layers.{i}."
            a = self.norm(x, prefix+"self_attn_layer_norm")
            name = prefix+"self_attn"
            kv = self.keys_values(a, name, self.encoder_heads)
            x = self.feed_forward(x+self.attention(a, kv, name, self.encoder_heads), prefix)
        encoded = self.norm(x, "encoder.layer_norm")
        return [self.keys_values(encoded, f"decoder.layers.{i}.encoder_attn", self.decoder_heads)
                for i in range(self.decoder_layers)]

    def decode(self, ids, pos, history, audio):
        x = self.w["decoder.embed_tokens.weight"][ids]
        x = x + self.w["decoder.embed_positions.weight"][pos:pos+x.shape[1]]
        for i in range(self.decoder_layers):
            prefix = f"decoder.layers.{i}."
            a = self.norm(x, prefix+"self_attn_layer_norm")
            name = prefix+"self_attn"
            kv = self.keys_values(a, name, self.decoder_heads)
            if history[i] is not None:
                kv = tuple(torch.cat((old, new), dim=2) for old, new in zip(history[i], kv))
            history[i] = kv
            x = x + self.attention(a, kv, name, self.decoder_heads, causal=ids.shape[1] > 1)
            a = self.norm(x, prefix+"encoder_attn_layer_norm")
            x = x + self.attention(a, audio[i], prefix+"encoder_attn", self.decoder_heads)
            x = self.feed_forward(x, prefix)
        return F.linear(self.norm(x[:, -1], "decoder.layer_norm"), self.w["decoder.embed_tokens.weight"])[0]

    def steps(self, data):
        language = data["language"]
        lang_id = self.gen["lang_to_id"].get(f"<|{language}|>")
        if lang_id is None or data["sample_rate"] != 16000:
            raise ValueError("expected a supported language code and 16000 Hz mono PCM")
        pcm = base64.b64decode(data["pcm_s16le"], validate=True)
        if len(pcm) % 2 or not 0 < len(pcm) <= 30 * 16000 * 2:
            raise ValueError("expected up to 30 seconds of signed 16-bit mono audio")
        waveform = np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768
        prefix = [self.gen["decoder_start_token_id"], lang_id, self.gen["task_to_id"]["transcribe"],
                  self.gen["no_timestamps_token_id"]]
        limit = data.get("max_tokens", self.max_target - len(prefix))
        if not isinstance(limit, int) or not 1 <= limit <= self.max_target - len(prefix):
            raise ValueError("invalid ASR decode limit")
        features = self.features(waveform, sampling_rate=16000, return_tensors="pt").input_features
        audio = self.encode(self.transfers.move(features, "cuda", "audio_features"))
        yield "asr_encode", 0, {"audio_samples": len(waveform), "sample_rate": 16000}, None
        pos = 0
        ids = torch.tensor([prefix], device="cuda")
        history = [None] * self.decoder_layers
        output = []
        while len(output) < limit:
            scores = self.decode(ids, pos, history, audio)
            scores[self.gen["suppress_tokens"]] = -torch.inf
            if not output:
                scores[self.gen["begin_suppress_tokens"]] = -torch.inf
            token = int(scores.argmax())
            eos = token == self.gen["eos_token_id"]
            if not eos:
                output.append(token)
            if eos or len(output) == limit:
                result = dict(text=self.tokenizer.decode(output, skip_special_tokens=True).strip(),
                              token_ids=output, finish_reason="eos" if eos else "length")
                yield "asr_decode", int(not eos), {}, result
                return
            pos += ids.shape[1]
            ids = torch.tensor([[token]], device="cuda")
            yield "asr_decode", 1, {}, None
