"""Share length-independent text position data within one Qwen3.5 prefill activation."""
import torch

from .layer_prefill import bind as bind_layers


def bind(decoder, group):
    body = decoder.body
    if body.config.model_type != "qwen3_5_text" or body.config.rope_parameters["rope_type"] != "default":
        raise ValueError("position prefix requires default Qwen3.5 text rotary embeddings")
    capacity = decoder.graph_capacity
    if capacity < 1:
        raise ValueError("position prefix requires a positive capacity")
    weight = body.embed_tokens.weight
    with torch.inference_mode():
        positions = torch.arange(capacity, device=weight.device)[None]
        rotation = body.rotary_emb(weight, positions[None].expand(3, -1, -1))
    return bind_layers(decoder, group, position_table=(positions, rotation))
