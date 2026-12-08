"""Replace only the last MLP in a local checkpoint and check the exact BF16 hidden output."""

import argparse
from pathlib import Path
from tests.harness.model_sources import load_qwen_sources
import torch

root = Path(__file__).resolve().parents[2]
model_sources = load_qwen_sources()
from model import TextGraph

p = argparse.ArgumentParser()
p.add_argument("model", type=Path)
a = p.parse_args()
g = TextGraph(a.model, model_sources / "build/muxrt_native.so", "cuda", 2200)
ids = [1, 21, 42]
ref, _ = g.forward(ids)
g.register_mlp(
    {"path": str(root / "src/plugins/llm/operators/swiglu.py"), "layers": [len(g.types) - 1]}
)
out, _ = g.forward(ids)
torch.testing.assert_close(out, ref, rtol=0, atol=0)
