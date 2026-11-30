"""Whisper Tiny multilingual encoder and incremental greedy decoder on one GPU."""
import base64
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from transformers import WhisperFeatureExtractor, WhisperTokenizerFast


class Transcriber:
    max_live_weight_lookups = 2
    entries = {"asr": "steps", "asr-stream": "stream"}

    def __init__(self, root, weights, transfers):
        self.transfers = transfers
        self.cuda_domain = "cuda:" + os.environ["CUDA_VISIBLE_DEVICES"]
        config = json.loads((root / "config.json").read_text())
        self.gen = json.loads((root / "generation_config.json").read_text())
        self.encoder_layers = config["encoder_layers"]
        self.decoder_layers = config["decoder_layers"]
        self.encoder_heads = config["encoder_attention_heads"]
        self.decoder_heads = config["decoder_attention_heads"]
        self.max_target = config["max_target_positions"]
        self.features = WhisperFeatureExtractor.from_pretrained(root, local_files_only=True)
        self.tokenizer = WhisperTokenizerFast.from_pretrained(root, local_files_only=True)
        self.w = weights
        self.names = {key.removeprefix("model."): key for key in weights}

    def fixed_warmup(self, plan):
        audio_samples = 30 * 16000
        features = self.features(np.zeros(audio_samples, dtype="float32"), sampling_rate=16000,
                                 return_tensors="pt").input_features
        audio = self.encode(self.transfers.move(features, "cuda", "audio_features"))
        first = torch.tensor([[self.gen["decoder_start_token_id"]]], device="cuda")
        history = [None] * self.decoder_layers
        self.decode(first, 0, history, audio)
        for i, pair in enumerate(history):
            history[i] = tuple(t.expand(-1, -1, self.max_target - 1, -1).contiguous() for t in pair)
        self.decode(first, self.max_target - 1, history, audio)
        return {"audio_samples": audio_samples, "decoder_positions": self.max_target}

    def weight(self, name):
        return self.w[self.names[name]]

    def norm(self, x, name):
        return F.layer_norm(x, (x.shape[-1],), self.weight(name+".weight"), self.weight(name+".bias"))

    def linear(self, x, name):
        bias = name+".bias"
        return F.linear(x, self.weight(name+".weight"), self.weight(bias) if bias in self.names else None)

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
            x = F.gelu(F.conv1d(x, self.weight(n+".weight"), self.weight(n+".bias"), stride=stride, padding=1))
        x = x.transpose(1, 2) + self.weight("encoder.embed_positions.weight")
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
        x = self.weight("decoder.embed_tokens.weight")[ids]
        x = x + self.weight("decoder.embed_positions.weight")[pos:pos+x.shape[1]]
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
        return F.linear(self.norm(x[:, -1], "decoder.layer_norm"), self.weight("decoder.embed_tokens.weight"))[0]

    def steps(self, data):
        pcm = base64.b64decode(data["pcm_s16le"], validate=True)
        yield from self.transcribe(pcm, *self.settings(data))

    def settings(self, data):
        lang_id = self.gen["lang_to_id"].get(f"<|{data['language']}|>")
        if lang_id is None or data["sample_rate"] != 16000:
            raise ValueError("expected a supported language code and 16000 Hz mono PCM")
        prefix = [self.gen["decoder_start_token_id"], lang_id, self.gen["task_to_id"]["transcribe"],
                  self.gen["no_timestamps_token_id"]]
        limit = data.get("max_tokens", self.max_target - len(prefix))
        if not isinstance(limit, int) or not 1 <= limit <= self.max_target - len(prefix):
            raise ValueError("invalid ASR decode limit")
        return prefix, limit

    def transcribe(self, pcm, prefix, limit):
        if len(pcm) % 2 or not 0 < len(pcm) <= 30 * 16000 * 2:
            raise ValueError("expected up to 30 seconds of signed 16-bit mono audio")
        waveform = np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768
        features = self.features(waveform, sampling_rate=16000, return_tensors="pt").input_features
        audio = self.encode(self.transfers.move(features, "cuda", "audio_features"))
        # Each projection creates an independent storage. The head reshapes are views of it.
        audio_bytes = sum(t.untyped_storage().nbytes() for pair in audio for t in pair)
        allocated = {self.cuda_domain: audio_bytes, "cpu:0": len(pcm)}
        yield dict(phase="asr_encode", next_phase="asr_decode", work=dict(unit="audio_samples", count=len(waveform)),
                   telemetry=dict(audio_samples=len(waveform), sample_rate=16000, session_allocated_bytes=allocated))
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
                yield dict(phase="asr_decode", tokens=int(not eos), output=result)
                return
            pos += ids.shape[1]
            ids = torch.tensor([[token]], device="cuda")
            cache_bytes = sum(t.untyped_storage().nbytes() for pair in history for t in pair)
            yield dict(phase="asr_decode", next_phase="asr_decode", tokens=1,
                       telemetry=dict(session_allocated_bytes={self.cuda_domain: audio_bytes + cache_bytes,
                                                               "cpu:0": len(pcm)}))

    def stream(self, data):
        return AudioStream(self, data)


class AudioStream:
    """One utterance. A preview is revisable until the producer closes the input."""
    def __init__(self, model, data):
        self.model = model
        self.settings = model.settings(data)
        interval = data.get("preview_interval_ms", 1000)
        if type(interval) is not int or interval < 1:
            raise ValueError("preview_interval_ms must be a positive integer")
        self.interval_samples = interval * 16
        self.pcm = bytearray()
        self.preview_samples = 0
        self.preview = None
        self.last = False
        self.decoder = None

    def append(self, chunk):
        data = chunk["data"]
        audio = base64.b64decode(data["pcm_s16le"], validate=True)
        if data["start_sample"] != len(self.pcm) // 2:
            raise ValueError("audio offset does not match accepted sample count")
        if len(audio) % 2 or len(self.pcm) + len(audio) > 960000:
            raise ValueError("expected signed 16-bit PCM within one 30-second utterance")
        if not audio and (not chunk["end"] or not self.pcm):
            raise ValueError("empty audio only closes an existing utterance")
        self.pcm.extend(audio)
        self.last = chunk["end"]
        samples = len(self.pcm) // 2
        if samples > self.preview_samples and (self.last or samples - self.preview_samples >= self.interval_samples):
            self.decoder = self.model.transcribe(self.pcm, *self.settings)

    def __next__(self):
        samples = len(self.pcm) // 2
        count = 0
        if self.decoder is not None:
            step = next(self.decoder)
            if step.get("output") is None:
                return step
            count = step["tokens"]
            self.preview = step["output"]
            self.preview_samples = samples
            self.decoder.close()
            self.decoder = None
        if self.last:
            return dict(phase="asr_final", tokens=count, output=dict(self.preview, audio_samples=samples))
        update = dict(accepted_samples=samples, transcribed_samples=self.preview_samples,
                      text=self.preview["text"] if self.preview is not None else None)
        return dict(phase="asr_listen", next_phase="asr_encode", tokens=count, input_boundary=dict(update=update),
                    telemetry=dict(session_allocated_bytes={self.model.cuda_domain: 0, "cpu:0": len(self.pcm)}))

    def close(self):
        if self.decoder is not None:
            self.decoder.close()
        self.pcm.clear()


Model = Transcriber
