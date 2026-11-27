"""GPU BERT encoder with CLS pooling for the Chinese BGE-small checkpoint."""
import json
from contextlib import closing

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer


class Encoder:
    max_live_weight_lookups = 2
    entries = {"embedding": "steps"}

    def __init__(self, root, weights, transfers):
        self.transfers = transfers
        cfg = json.loads((root / "config.json").read_text())
        self.heads = cfg["num_attention_heads"]
        self.layers = cfg["num_hidden_layers"]
        self.limit = cfg["max_position_embeddings"]
        self.epsilon = cfg["layer_norm_eps"]
        self.tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
        self.w = weights

    def warmup(self, config):
        # The deployment supplies representative inputs for this encoder.
        with closing(self.steps(config)) as steps:
            result = next(steps)
        return {"texts":result["work"]["count"], "encoded_tokens":result["tokens"]}

    def norm(self, x, name):
        return F.layer_norm(x, (x.shape[-1],), self.w[name+".weight"],
                            self.w[name+".bias"], self.epsilon)

    def linear(self, x, name):
        return F.linear(x, self.w[name+".weight"], self.w[name+".bias"])

    def steps(self, data):
        texts = data["texts"]
        if not isinstance(texts, list) or not 1 <= len(texts) <= 8 or not all(isinstance(t, str) for t in texts):
            raise ValueError("embedding expects 1 to 8 strings in texts")
        batch = self.tokenizer(texts, padding=True, return_tensors="pt")
        if batch.input_ids.shape[1] > self.limit:
            raise ValueError("text exceeds model context")
        count = int(batch.attention_mask.sum())
        for key, tensor in batch.items():
            batch[key] = self.transfers.move(tensor, "cuda", "encoded_input")
        ids = batch.input_ids
        positions = torch.arange(ids.shape[1], device=ids.device)
        x = (self.w["embeddings.word_embeddings.weight"][ids]
             + self.w["embeddings.token_type_embeddings.weight"][batch.token_type_ids]
             + self.w["embeddings.position_embeddings.weight"][positions])
        x = self.norm(x, "embeddings.LayerNorm")
        mask = batch.attention_mask[:, None, None, :].bool()
        for i in range(self.layers):
            prefix = f"encoder.layer.{i}."
            q, k, v = [self.linear(x, prefix+"attention.self."+name)
                       .unflatten(-1, (self.heads, -1)).transpose(1, 2)
                       for name in ("query", "key", "value")]
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            projected = self.linear(attn.transpose(1, 2).flatten(2), prefix+"attention.output.dense")
            x = self.norm(x + projected, prefix+"attention.output.LayerNorm")
            ff = F.gelu(self.linear(x, prefix+"intermediate.dense"))
            x = self.norm(x + self.linear(ff, prefix+"output.dense"), prefix+"output.LayerNorm")
        vectors = F.normalize(x[:, 0], dim=-1)
        output = dict(vectors=vectors.tolist())
        if data.get("return_usage"):
            output["usage"] = dict(input_tokens=count)
        yield dict(phase="embedding", tokens=count, work=dict(unit="texts", count=len(texts)),
                   telemetry=dict(samples=len(texts)), output=output)


Model = Encoder
