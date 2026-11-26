"""Replace one or more SwiGLU layers with this independently distributed operator."""

import torch.nn.functional as F


def forward(norm, weights):
    if "mlp.gate_up_proj.weight" in weights:
        gate, up = F.linear(norm, weights["mlp.gate_up_proj.weight"]).chunk(2, -1)
    else:
        gate = F.linear(norm, weights["mlp.gate_proj.weight"])
        up = F.linear(norm, weights["mlp.up_proj.weight"])
    return F.linear(F.silu(gate) * up, weights["mlp.down_proj.weight"])
