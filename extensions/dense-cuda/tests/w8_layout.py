"""Test the installed Qwen3 inspector with a one-layer SafeTensors header."""
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory


def inspect(plugin, root, config, tensors, valid):
    (root/"config.json").write_text(json.dumps(config))
    entries = {}
    size = 0
    for name, (dtype, dims) in tensors.items():
        end = size + math.prod(dims)*{"BF16": 2, "F32": 4, "I8": 1}[dtype]
        entries[name] = dict(dtype=dtype, shape=dims, data_offsets=[size, end])
        size = end
    header = json.dumps(entries).encode()
    with (root/"model.safetensors").open("wb") as f:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        f.truncate(f.tell()+size)
    run = subprocess.run([plugin/"worker", "--inspect", root, plugin/"plugin.json"],
                         capture_output=True, text=True)
    if run.returncode != (0 if valid else 1):
        raise RuntimeError(f"unexpected inspector result {run.returncode} {run.stderr}")


def test(plugin, root):
    config = dict(architectures=["Qwen3ForCausalLM"], model_type="qwen3", hidden_size=64,
                  intermediate_size=128, num_hidden_layers=1, vocab_size=256,
                  num_attention_heads=1, num_key_value_heads=1, rms_norm_eps=1e-6,
                  rope_theta=10000, tie_word_embeddings=True, hidden_act="silu",
                  max_position_embeddings=1024, quantization_config=dict(quant_method="dense-w8-row-v1"))
    tensors = {"model.embed_tokens.weight": ("BF16", [256, 64]), "model.norm.weight": ("BF16", [64])}
    prefix = "model.layers.0."
    for name in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"):
        tensors[prefix+name+".weight"] = ("BF16", [64])
    for name in ("q", "k", "v", "o", "up", "gate", "down"):
        stem = prefix+("self_attn." if len(name)==1 else "mlp.")+name+"_proj.weight"
        rows = 128 if name in ("up", "gate") else 64
        tensors[stem] = ("I8", [rows, 128 if name=="down" else 64])
        tensors[stem+"_scale"] = ("F32", [rows, 1])
    inspect(plugin, root, config, tensors, True)
    for layout in (None, {"quant_method": "other"}, dict(config["quantization_config"], zero_point=1)):
        inspect(plugin, root, dict(config, quantization_config=layout), tensors, False)
    plain = config.copy()
    del plain["quantization_config"]
    inspect(plugin, root, plain, tensors, False)
    for key, replacement in [(stem, ("BF16", [64, 128])), (stem+"_scale", ("F32", [1, 64])),
                             (stem+"_scale", ("BF16", [64, 1])), ("model.norm.weight", ("I8", [64]))]:
        inspect(plugin, root, config, {**tensors, key: replacement}, False)
    del tensors[stem+"_scale"]
    inspect(plugin, root, config, tensors, False)


if __name__ == "__main__":
    with TemporaryDirectory() as d:
        test(Path(sys.argv[1])/"plugins/qk-norm", Path(d))
