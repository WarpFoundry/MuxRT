"""A forced partial mismatch must roll the target state back before returning from a verification tick."""

from pathlib import Path
import sys
from types import SimpleNamespace
import torch

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "src/plugins/models/qwen"))
from tests.plugins.drafting import Verifier


class Graph:
    def __init__(self):
        self.weights = self

    def forward(self, tokens, state):
        return torch.tensor(tokens), state + tokens

    def vocabulary(self, h):
        return torch.nn.functional.one_hot(h + 1, 16)


worker = SimpleNamespace(
    device="cpu",
    torch=torch,
    plan={"chunk": 4},
    sessions={"x": True},
    graph=Graph(),
    stop_ids={15},
)
v = Verifier({"path": str(root / "src/plugins/decoding/ngram.py")})
v.draft.propose = lambda *args: [4, 9, 8]
s = {"ids": [1, 2], "out": [3], "limit": 10, "state": [1, 2]}
accepted, verified = v.advance(worker, s, 3)
assert (
    (accepted, verified) == (1, True)
    and s["state"] == [1, 2, 3, 4]
    and s["out"] == [3, 4]
    and s["next"] == 5
)
