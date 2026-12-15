"""Compare two input orders with torch BF16 linear on the same CUDA device."""
import ctypes as ct
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open


def pack(x):
    return x.view(len(x),-1,8,32).transpose(2,3).contiguous().view_as(x)


def compare(run,weights,rows):
    cols,width = weights.shape
    x = torch.randn(((rows+31)//32*32,width),device="cuda").bfloat16()
    reference = torch.nn.functional.linear(x[:rows],weights)
    out = torch.empty((rows,cols),device="cuda")
    result = dict(rows=rows,cols=cols,width=width)
    for name,a,b in (("original",x,weights),("packed",pack(x),pack(weights))):
        torch.cuda.synchronize()
        if run(rows,cols,width,a.data_ptr(),b.data_ptr(),out.data_ptr()):
            raise RuntimeError("projection failed")
        torch.cuda.synchronize()
        error = (out.bfloat16().float()-reference.float()).abs()
        result[name] = dict(different=int(error.count_nonzero()),max_error=float(error.max()),
                            mean_error=float(error.mean()))
    return result


if __name__=="__main__":
    model = Path(sys.argv[1])
    run = ct.CDLL(sys.argv[2]).projection
    run.argtypes = [ct.c_uint]*3+[ct.c_void_p]*3
    index = json.loads((model/"model.safetensors.index.json").read_text())["weight_map"]
    torch.manual_seed(4827)
    if "--full" in sys.argv:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    def matrix(name):
        key = "model.layers.0."+name+"_proj.weight"
        with safe_open(model/index[key],framework="pt",device=0) as f:
            return f.get_tensor(key)
    results = []
    for group in (("self_attn.q","self_attn.k","self_attn.v"),("self_attn.o",),
                  ("mlp.gate","mlp.up"),("mlp.down",)):
        weights = torch.cat([matrix(name) for name in group])
        for rows in (33,65,128,156,207,256):
            results.append(compare(run,weights,rows))
    print(json.dumps(dict(torch=torch.__version__,gpu=torch.cuda.get_device_name(),
                          reduced=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                          results=results),indent=2))
