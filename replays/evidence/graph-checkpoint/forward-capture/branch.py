from pathlib import Path
from types import SimpleNamespace
import json, subprocess, sys
import torch
from transformers import LlamaConfig, LlamaModel
from axonmill.compilers.export_decoder import export_forward


class Branch(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=128, max_position_embeddings=64)
        cfg = LlamaConfig(vocab_size=128, hidden_size=128, intermediate_size=256,
                          num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                          max_position_embeddings=64, attn_implementation="eager")
        self.core = LlamaModel(cfg)
        self.side = torch.nn.Linear(128, 128, bias=False)
        self.gate = torch.nn.Linear(128, 128, bias=False)
        self.readout = torch.nn.Linear(128, 128, bias=False)

    def forward(self, tokens, use_cache):
        h = self.core(tokens, use_cache=use_cache).last_hidden_state
        branch = self.side(h) * torch.nn.functional.silu(self.gate(h))
        return SimpleNamespace(logits=self.readout(h + branch))


@torch.no_grad()
def replay(host, root):
    torch.manual_seed(37)
    model = Branch().eval().bfloat16()
    export_forward(model, root/"exports", 64)
    pair = root/"pair"
    subprocess.run([sys.executable, "-Bm", "axonmill", "decoder-v1", "--muxrt", host,
                    "--graph", root/"exports/decoder.onnx", "--peer-graph", root/"exports/decoder.pt2",
                    "--prefill-rows", "16", "--stream-turns", "16", "--output", pair], check=True)
    rows = []
    for n in [1, 16, 17, 33]:
        tokens = torch.arange(n)[None]
        for _ in range(8):
            nxt = model(tokens, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
            tokens = torch.cat([tokens, nxt], dim=1)
        row = dict(length=n, source=tokens[0, n:].tolist())
        req = dict(id="live", task="forward", model="graph", input=dict(token_ids=list(range(n)), max_new_tokens=8))
        for frontend in ("onnx", "pt2"):
            result = subprocess.check_output([host, "stream", pair/frontend/"deploy.json"],
                                             input=(json.dumps(req)+"\n").encode())
            row[frontend] = json.loads(result)["ok"]["token_ids"]
        rows.append(row)
    print(json.dumps(rows, indent=2))
    if not all(r["source"] == r["onnx"] == r["pt2"] for r in rows):
        raise ValueError("different greedy outputs")


if __name__ == "__main__":
    replay(*map(Path, sys.argv[1:]))
