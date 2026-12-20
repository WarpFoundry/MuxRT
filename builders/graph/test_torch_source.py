"""Check Torch source bindings before either task lowers exported nodes."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch

from .spatial import from_torch
from .torch_source import weight_chunks
from .frontends import torch_graph


class Frozen(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("gain", torch.full((4, 8), 2., dtype=torch.bfloat16), persistent=False)
        self.bias = torch.full((4, 8), 3., dtype=torch.bfloat16)

    def forward(self, x):
        return x*self.gain + self.bias


class TorchSource(TestCase):
    def export(self, model, width=8):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name)/"graph.pt2"
        program = torch.export.export(model, (torch.ones(4, width, dtype=torch.bfloat16),))
        torch.export.save(program, path)
        return path

    def test_chunks_preserve_layout_and_singleton_tail(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            w = torch.arange(35).reshape(5, 7).to(dtype)
            w[0, 0] = -0.
            for src in (w.t(), w[:, ::2], w[0, ::2], w[:, :1], w[0, :1].expand(7, 1),
                        w.unsqueeze(0).expand(3, 5, 7)):
                row = src[0].numel()*src.element_size()
                chunks = list(weight_chunks(src, row*2+1))
                self.assertTrue(all(len(c) <= row*2 for c in chunks))
                expected = src.clone(memory_format=torch.contiguous_format).view(torch.uint8).numpy().tobytes()
                self.assertEqual(b"".join(chunks), expected)

    def test_streamed_projection_uses_row_blocks(self):
        class Transposed(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("w", torch.arange(32*65537).reshape(32, -1).bfloat16().t())

            def forward(self, x):
                return torch.nn.functional.linear(x, self.w)

        model = Transposed()
        path = self.export(model, width=32)
        blocks = list(torch_graph(path, stream=True)._chunks())
        self.assertEqual(list(map(len, blocks)), [4 << 20, 64])
        actual = b"".join(blocks)
        self.assertEqual(actual, model.w.contiguous().view(torch.uint8).numpy().tobytes())

    def test_lifted_bindings(self):
        model = Frozen()
        self.assertFalse(model.state_dict())
        graph = torch_graph(self.export(model))
        self.assertEqual([node["op"] for node in graph.nodes], ["input", "mul", "add"])
        expected = torch.cat([model.gain, model.bias]).view(torch.uint8).numpy().tobytes()
        self.assertEqual(graph.weights, expected)

    def test_reject_multiple_outputs_before_task_lowering(self):
        class Pair(torch.nn.Module):
            def forward(self, x):
                return x, x+x

        path = self.export(Pair())
        for load in (torch_graph, lambda path: from_torch(path, None)):
            with self.assertRaisesRegex(ValueError, "one immutable output"):
                load(path)
