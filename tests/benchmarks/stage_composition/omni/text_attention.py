"""Use the checkpoint's ordinary causal attention when all three text coordinates coincide."""

from copy import copy

import torch
from torch import nn
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention


def with_children(module):
    view = copy(module)
    view._modules = module._modules.copy()
    return view


class TextRotary(nn.Module):
    def __init__(self, rotary):
        super().__init__()
        self.rotary = rotary

    def forward(self, hidden, positions):
        cos, sin = self.rotary(hidden, positions)
        return cos[0], sin[0]


def bind_text_attention(text):
    # Prefill still uses the checkpoint's original multimodal text model.
    layers = []
    for layer in text.layers:
        source = layer.self_attn
        with torch.device("meta"):
            attention = Qwen2Attention(source.config, source.layer_idx)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(attention, name, getattr(source, name))
        view = with_children(layer)
        view.self_attn = attention.eval()
        layers.append(view)
    decode = with_children(text)
    decode.layers = nn.ModuleList(layers)
    decode.rotary_emb = TextRotary(text.rotary_emb)
    return decode
