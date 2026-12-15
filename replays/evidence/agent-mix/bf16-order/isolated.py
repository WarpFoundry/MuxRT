import ctypes as ct
import json
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors import safe_open

model = Path(sys.argv[1])
index = json.loads((model/"model.safetensors.index.json").read_text())["weight_map"]
run = ct.CDLL("./isolated.so").run
run.argtypes = [ct.c_int]+[ct.c_void_p]*13


def read(name):
    data = np.fromfile(name, np.float32).reshape(192, -1)
    return torch.tensor(data, device="cuda")


def weight(key):
    with safe_open(model/index[key], framework="pt", device=0) as f:
        return f.get_tensor(key)


pos = torch.zeros((192, 2), device="cuda", dtype=torch.int32)
pos[:, 1] = torch.arange(192)
ids = json.loads(Path("deep/ids.json").read_text())
hidden = weight("model.embed_tokens.weight")[ids].float()
result = []
for layer in range(36):
    prefix = f"model.layers.{layer}."
    wi, wp, wq, wk = [weight(prefix+op+".weight") for op in (
        "input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm")]
    base = layer*4
    q, k, v = [x.contiguous() for x in read(f"deep/{base}-y").split([4096,1024,1024], dim=1)]
    gate, up = [x.contiguous() for x in read(f"deep/{base+2}-y").chunk(2, dim=1)]
    residual = hidden.bfloat16().float()+read(f"deep/{base+1}-y")
    before = torch.empty_like(hidden)
    after = torch.empty_like(hidden)
    tensors = (pos, q, k, wq, wk, hidden, wi, before, residual, wp, after, gate, up)
    torch.cuda.synchronize()
    run(layer, *(x.data_ptr() for x in tensors))
    torch.cuda.synchronize()
    refs = [read(f"reference/{layer}-{key}") for key in "qkv"]
    refs += [read(f"deep/{base+i}-x") for i in (0, 2, 3)]
    result.append([int((a!=b).sum()) for a,b in zip((q,k,v,before,after,gate),refs,strict=True)])
    hidden = residual+read(f"deep/{base+3}-y")
print(json.dumps(result))
