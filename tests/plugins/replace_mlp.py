"""Replace only the last MLP in a local checkpoint and check the exact BF16 hidden output."""

import argparse
from pathlib import Path
import sys
import torch

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "src/plugins/models/qwen"))
from model import TextGraph

p = argparse.ArgumentParser()
p.add_argument("model", type=Path)
a = p.parse_args()
g = TextGraph(a.model, root / "build/muxrt_native.so", "cuda", 2200)
ids = [1, 21, 42]
ref, _ = g.forward(ids)
g.register_mlp(
    {"path": str(root / "src/plugins/operators/swiglu.py"), "layers": [len(g.types) - 1]}
)
out, _ = g.forward(ids)
torch.testing.assert_close(out, ref, rtol=0, atol=0)
