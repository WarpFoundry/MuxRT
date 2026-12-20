"""Check Torch source bindings before either task lowers exported nodes."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch

from .denoiser import from_torch
from .frontends import torch_graph


class Frozen(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("gain", torch.full((4, 8), 2., dtype=torch.bfloat16), persistent=False)
        self.bias = torch.full((4, 8), 3., dtype=torch.bfloat16)

    def forward(self, x):
        return x*self.gain + self.bias


class TorchSource(TestCase):
    def export(self, model):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name)/"graph.pt2"
        program = torch.export.export(model, (torch.ones(4, 8, dtype=torch.bfloat16),))
        torch.export.save(program, path)
        return path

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
