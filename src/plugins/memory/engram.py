"""Optional model-owned n-gram memory. Tables and learned gates are separate release roles."""

from collections import OrderedDict
import json
from pathlib import Path
import torch
from safetensors import safe_open


class Table:
    def __init__(self, manifest, root, device):
        self.device = device
        self.order = manifest["order"]
        self.seed = manifest["hash_base"]
        self.limit = manifest.get("cache_rows", 256)
        if self.order < 1 or self.limit < 0:
            raise ValueError("invalid memory table config")
        with safe_open(root / manifest["table"], framework="pt") as f:
            self.table = f.get_tensor("table")
        if manifest.get("resident") == "device":
            self.table = self.table.to(device)
        self.cache = OrderedDict()
        self.stream = (
            torch.cuda.Stream() if device == "cuda" and not self.table.is_cuda else None
        )

    def prefetch(self, tokens, previous):
        sequence = (
            ([0] * (self.order - 1) + previous)[-(self.order - 1) :] + tokens
            if self.order > 1
            else tokens
        )
        indices = []
        for i in range(len(tokens)):
            key = 0
            for token in sequence[i : i + self.order]:
                key = (key * self.seed + token) % len(self.table)
            indices.append(key)
        ids = torch.tensor(indices, device=self.table.device)
        if self.table.is_cuda:
            return self.table.index_select(0, ids), None
        missing = sorted(set(indices) - self.cache.keys())

        def gather():
            fresh = self.table[missing].to(self.device) if missing else ()
            mapping = {**self.cache, **dict(zip(missing, fresh))}
            rows = torch.stack([mapping[i] for i in indices])
            for i in indices:
                self.cache[i] = mapping[i]
                self.cache.move_to_end(i)
            while len(self.cache) > self.limit:
                self.cache.popitem(last=False)
            return rows

        if self.stream is None:
            return gather(), None
        with torch.cuda.stream(self.stream):
            rows = gather()
            event = self.stream.record_event()
        return rows, event


class Engram:
    def __init__(self, path, placements):
        path = Path(path)
        conf = json.loads(path.read_text())
        if conf["format"] not in ("muxrt-ngram-gate-v1", "edge-ngram-gate-v1"):
            raise ValueError("unknown memory ABI")
        self.layers = {}
        self.window = 0
        with safe_open(path.parent / conf["index"], framework="pt") as f:
            self.ids = f.get_tensor("ids").long()
        for layer in conf["layers"]:
            i = layer["layer"]
            dev = placements[i]
            if i in self.layers:
                raise ValueError("duplicate memory layer")
            table = Table(layer, path.parent, dev)
            with safe_open(path.parent / layer["projection"], framework="pt") as f:
                gate = f.get_tensor("gate").to(dev)
                value = f.get_tensor("value").to(dev)
            self.window = max(self.window, table.order - 1)
            self.layers[i] = table, gate, value

    def prepare(self, tokens, previous):
        tokens = self.ids[tokens].tolist()
        result = {
            i: t.prefetch(tokens, previous) for i, (t, _, __) in self.layers.items()
        }
        return result, (previous + tokens)[-self.window :] if self.window else []

    def apply(self, i, x, ticket):
        rows, event = ticket
        if event is not None:
            stream = torch.cuda.current_stream(x.device)
            stream.wait_event(event)
            rows.record_stream(stream)
        _, gate, value = self.layers[i]
        k = torch.nn.functional.linear(rows, gate)
        v = torch.nn.functional.linear(rows, value)
        strength = (x.float() * k.float()).sum(-1, keepdim=True) / (x.shape[-1] ** 0.5)
        return x + strength.sigmoid().to(x.dtype) * v.to(x.dtype)
