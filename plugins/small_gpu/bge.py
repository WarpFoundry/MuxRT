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

    def fixed_warmup(self, plan):
        width = min(plan["max_sessions"], plan.get("batch", {}).get("embedding", 1))
        # Each admitted request can contain eight independent texts. Exercise the actual encoder.
        groups = [{"texts": ["中" * (self.limit - 2)] * 8, "return_usage": True}] * width
        rows = self.predict_batch("embedding", groups)
        if any(row["ok"]["usage"]["input_tokens"] != 8 * self.limit for row in rows):
            raise ValueError("boundary tokenizer input did not fill the declared sequence length")
        return {"batch": width, "texts": width * 8, "sequence_length": self.limit}

    def norm(self, x, name):
        return F.layer_norm(x, (x.shape[-1],), self.w[name+".weight"],
                            self.w[name+".bias"], self.epsilon)

    def linear(self, x, name):
        return F.linear(x, self.w[name+".weight"], self.w[name+".bias"])

    @staticmethod
    def texts(data):
        texts = data["texts"]
        if not isinstance(texts, list) or not 1 <= len(texts) <= 8 or not all(isinstance(t, str) for t in texts):
            raise ValueError("embedding expects 1 to 8 strings in texts")
        return texts

    def encode(self, texts):
        batch = self.tokenizer(texts, padding=True, return_tensors="pt")
        if batch.input_ids.shape[1] > self.limit:
            raise ValueError("text exceeds model context")
        counts = batch.attention_mask.sum(dim=1).tolist()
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
        return vectors.tolist(), counts

    @staticmethod
    def output(data, vectors, count):
        result = {"vectors": vectors}
        if data.get("return_usage"):
            result["usage"] = {"input_tokens": count}
        return result

    def steps(self, data):
        texts = self.texts(data)
        vectors, counts = self.encode(texts)
        yield dict(phase="embedding", tokens=sum(counts), work=dict(unit="texts", count=len(texts)),
                   telemetry=dict(samples=len(texts)), output=self.output(data, vectors, sum(counts)))

    def predict_batch(self, task, rows):
        # Preserve row-local errors, including an overlong sequence rejected by the tokenizer path.
        try:
            groups = [self.texts(row) for row in rows]
            vectors, counts = self.encode([text for group in groups for text in group])
        except (ValueError, TypeError, KeyError):
            results = []
            for row in rows:
                try:
                    with closing(self.steps(row)) as steps:
                        results.append({"ok": next(steps)["output"]})
                except (ValueError, TypeError, KeyError) as error:
                    results.append({"error": str(error)})
            return results
        results = []
        offset = 0
        for row, group in zip(rows, groups, strict=True):
            end = offset + len(group)
            results.append({"ok": self.output(row, vectors[offset:end], sum(counts[offset:end]))})
            offset = end
        return results


Model = Encoder
