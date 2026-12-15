"""Run scalar and tensor prefill on every BF16/W8 fusion boundary against CPU FP64.

Usage: python3 mixed_layout.py UNPACKED_RELEASE QWEN3_TOKENIZER_DIRECTORY
"""
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


def fixture(dest, tokenizer):
    rng = np.random.default_rng(1249)
    entries = {}
    data = bytearray()
    ignore = ["lm_head"]

    def add(key, dtype, value):
        start = len(data)
        data.extend(value.tobytes())
        entries[key] = dict(dtype=dtype, shape=value.shape, data_offsets=[start,len(data)])

    def bf16(x):
        return (x.astype("<f4").view("<u4") >> 16).astype("<u2")

    def matrix(name, rows, cols, keep):
        # Small integer multiples of a power of two are exact in both formats.
        codes = rng.integers(-7,8,size=(rows,cols),dtype=np.int8)
        if keep:
            ignore.append(name)
            add(name+".weight","BF16",bf16(codes/128))
        else:
            add(name+".weight_packed","I32",(codes.view("u1") ^ 128).view("<i4"))
            add(name+".weight_shape","I64",np.array([rows,cols],dtype="<i8"))
            add(name+".weight_scale","BF16",bf16(np.full((rows,1),1/128)))

    hidden, inner, vocab = 256, 512, 16384
    add("model.embed_tokens.weight","BF16",bf16(rng.standard_normal((vocab,hidden))/32))
    add("model.norm.weight","BF16",bf16(np.ones(hidden)))
    for layer in range(3):
        p = f"model.layers.{layer}."
        for key in ("input_layernorm","post_attention_layernorm"):
            add(p+key+".weight","BF16",bf16(np.ones(hidden)))
        for key in ("q_norm","k_norm"):
            add(p+"self_attn."+key+".weight","BF16",bf16(np.ones(64)))
        for key in "qkv":
            matrix(p+"self_attn."+key+"_proj",hidden,hidden,layer==0)
        matrix(p+"self_attn.o_proj",hidden,hidden,layer==1)
        for key in ("gate","up"):
            matrix(p+"mlp."+key+"_proj",inner,hidden,layer==0)
        matrix(p+"mlp.down_proj",hidden,inner,layer==1)

    weights = dict(num_bits=8, type="int", strategy="channel", symmetric=True, dynamic=False)
    config = dict(architectures=["Qwen3ForCausalLM"], model_type="qwen3", hidden_size=hidden,
                  intermediate_size=inner, num_hidden_layers=3, vocab_size=vocab,
                  num_attention_heads=4, num_key_value_heads=4, head_dim=64, rms_norm_eps=1e-6,
                  rope_theta=10000, tie_word_embeddings=True, hidden_act="silu",
                  max_position_embeddings=1024, quantization_config=dict(
                      quant_method="compressed-tensors", format="pack-quantized",
                      quantization_status="compressed", ignore=ignore,
                      config_groups=dict(group_0=dict(targets=["Linear"],weights=weights))))
    (dest/"config.json").write_text(json.dumps(config))
    for name in ("tokenizer.json","tokenizer_config.json"):
        shutil.copyfile(tokenizer/name,dest/name)
    header = json.dumps(entries).encode()
    header += b" "*(-len(header)%8)
    (dest/"model.safetensors").write_bytes(struct.pack("<Q",len(header))+header+data)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        model = Path(tmp)/"mixed"
        model.mkdir()
        fixture(model,Path(sys.argv[2]))
        subprocess.run(["sh", Path(__file__).with_name("check.sh"),sys.argv[1],model,"qk-norm"],check=True)
