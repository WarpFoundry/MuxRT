"""Verify canonical exported attention without importing a model adapter."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch

from .frontends import torch_graph


class Attention(torch.nn.Module):
    def __init__(self, fault=None):
        super().__init__()
        self.fault = fault
        self.register_buffer("cos", torch.ones(4, 8, dtype=torch.bfloat16))
        self.register_buffer("sin", torch.zeros(4, 8, dtype=torch.bfloat16))
        self.register_buffer("w", torch.ones(8, 16, dtype=torch.bfloat16))

    def forward(self, x):
        h = x.view(4, -1, 8)
        a, b = h.chunk(2, -1)
        direct = h * self.cos.unsqueeze(1)
        other = torch.cat((-a, b) if self.fault == "direction" else (-b, a), -1)
        query = (direct + other * self.sin.unsqueeze(1)).reshape_as(x)
        kv = torch.nn.functional.linear(x, self.w)
        keys = kv.view(4, -1, 8).transpose(0, 1).repeat_interleave(2, dim=0)
        values = kv.view(4, -1, 8).transpose(0, 1).repeat_interleave(2, dim=0)
        q = query.view(4, -1, 8).transpose(0, 1)
        scores = (q @ keys.transpose(1, 2)) * (1. if self.fault == "scale" else 8**-.5)
        mask = torch.ops.aten.full_like.default(scores, -torch.inf).triu(0 if self.fault == "mask" else 1)
        logits = torch.ops.aten._to_copy.default(scores + mask, dtype=torch.float32)
        probs = torch.softmax(logits, -1)
        weights = torch.ops.aten._to_copy.default(probs, dtype=torch.bfloat16)
        out = (weights @ values).transpose(0, 1).reshape_as(query)
        return out + direct.reshape_as(x) if self.fault == "shared" else out


class TorchAttention(TestCase):
    def capture(self, fault=None):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"decoder.pt2"
            x = torch.ones(4, 16, dtype=torch.bfloat16)
            torch.export.save(torch.export.export(Attention(fault), (x,)), path)
            return torch_graph(path)

    def test_split_rotation_and_grouped_keys(self):
        graph = self.capture()
        self.assertEqual([n["op"] for n in graph.nodes], ["input", "rotary", "linear", "causal_gqa"])
        self.assertEqual(graph.nodes[-1]["width"], 8)
        self.assertEqual(graph.sources["n3"], "reshape_as_1")

    def test_reject_unsafe_folds(self):
        for fault in ("direction", "scale", "mask", "shared"):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, "expected aten|shared attention"):
                self.capture(fault)
