"""Test the installed Qwen3 inspector with a one-layer SafeTensors header."""
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory


def inspect(plugin, root, config, tensors, valid, corrupt=False):
    (root/"config.json").write_text(json.dumps(config))
    entries = {}
    size = 0
    for name, (dtype, dims) in tensors.items():
        end = size + math.prod(dims)*{"BF16": 2, "F32": 4, "I8": 1, "I32": 4, "I64": 8}[dtype]
        entries[name] = dict(dtype=dtype, shape=dims, data_offsets=[size, end])
        size = end
    header = json.dumps(entries).encode()
    with (root/"model.safetensors").open("wb") as f:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        base = f.tell()
        f.truncate(base+size)
        for key, entry in entries.items():
            if key.endswith("_shape"):
                rows, width = tensors[key.removesuffix("_shape")+"_packed"][1]
                f.seek(base+entry["data_offsets"][0])
                f.write(struct.pack("<qq", rows, width*4+int(corrupt)))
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
    packed = {}
    for key, (dtype, dims) in tensors.items():
        if dtype == "I8":
            packed[key+"_packed"] = ("I32", [dims[0], dims[1]//4])
            packed[key+"_shape"] = ("I64", [2])
        else:
            packed[key] = ("BF16", dims)
    weights = dict(num_bits=8, type="int", symmetric=True, strategy="channel", group_size=None, dynamic=False)
    group = dict(targets=["Linear"], weights=weights, input_activations=None, output_activations=None, format=None)
    layout = dict(quant_method="compressed-tensors", format="pack-quantized", quantization_status="compressed",
                  ignore=["lm_head"], config_groups=dict(group_0=group), kv_cache_scheme=None,
                  global_compression_ratio=None, moe_sparsity_config=None)
    cfg = dict(config, quantization_config=layout)
    inspect(plugin, root, cfg, packed, True)
    # Mixed modules replace all three packed tensors with one BF16 weight.
    qkv = [prefix+"self_attn."+key+"_proj" for key in "qkv"]
    output = [prefix+"self_attn.o_proj"]
    pair = [prefix+"mlp."+key+"_proj" for key in ("gate","up")]
    down = [prefix+"mlp.down_proj"]

    def mixed(names, valid):
        weights = packed.copy()
        for module in names:
            key = module+".weight"
            weights[key] = ("BF16", tensors[key][1])
            for suffix in ("_packed","_scale","_shape"):
                del weights[key+suffix]
        mixed_cfg = dict(config, quantization_config=dict(layout, ignore=["lm_head", *names]))
        inspect(plugin, root, mixed_cfg, weights, valid)
        if valid:
            inspect(plugin, root, cfg, weights, False)
            inspect(plugin, root, mixed_cfg, packed, False)
            key = names[0]+".weight"
            inspect(plugin, root, mixed_cfg, {**weights,key: ("BF16",[1,1])}, False)
            inspect(plugin, root, mixed_cfg, {**weights,key+"_scale": packed[key+"_scale"]}, False)

    for names in (qkv, output, pair, down, pair+down, qkv+output):
        mixed(names, True)
    for names in (qkv[:1], qkv[1:], pair[:1], pair[1:], qkv+output+pair+down):
        mixed(names, False)
    for ignore in ([], "lm_head", ["lm_head", "lm_head"], ["lm_head", 42],
                   ["lm_head", "model.layers.1.mlp.down_proj"], ["lm_head", "re:.*"]):
        inspect(plugin, root, dict(config, quantization_config=dict(layout, ignore=ignore)), packed, False)
    inspect(plugin, root, cfg, packed, False, corrupt=True)
    inspect(plugin, root, cfg, {**packed, stem+"_scale": ("F32", [64, 1])}, False)
    for change in (dict(symmetric=False), dict(strategy="group"), dict(group_size=128), dict(num_bits=4)):
        group["weights"] = dict(weights, **change)
        inspect(plugin, root, cfg, packed, False)
    group["weights"] = weights
    group["input_activations"] = weights
    inspect(plugin, root, cfg, packed, False)
    del tensors[stem+"_scale"]
    inspect(plugin, root, config, tensors, False)


if __name__ == "__main__":
    with TemporaryDirectory() as d:
        test(Path(sys.argv[1])/"plugins/qk-norm", Path(d))
