"""Offline comparison of two channel-W8 artifacts against their BF16 source."""
from hashlib import file_digest
import json
from pathlib import Path
import sys

from safetensors.torch import load_file
import torch


def files(root):
    result = {}
    for path in sorted(root.iterdir()):
        if path.suffix in (".json", ".safetensors"):
            with path.open("rb") as f:
                result[path.name] = file_digest(f, "sha256").hexdigest()
    return result


def check(source, original, candidate):
    torch.set_num_threads(3)
    manifests = [files(p) for p in (source, original, candidate)]
    if any(manifests[2].get(k) != v for k,v in manifests[1].items() if k.endswith(".json")):
        raise ValueError("configuration, tokenizer or index changed")
    sums = [0., 0.]
    count = matrices = 0
    for path in sorted(source.glob("*.safetensors")):
        controls = [load_file(p/path.name) for p in (original, candidate)]
        for name, tensor in load_file(path).items():
            if not name.endswith("_proj.weight"):
                if any(not torch.equal(t.pop(name), tensor) for t in controls):
                    raise ValueError(f"changed unquantized tensor {name}")
                continue
            x = tensor.float()
            matrices += 1
            count += x.numel()
            for i, tensors in enumerate(controls):
                packed = tensors.pop(name+"_packed")
                scale = tensors.pop(name+"_scale")
                shape = tensors.pop(name+"_shape")
                if (shape.tolist() != list(x.shape) or packed.dtype != torch.int32
                        or scale.dtype != torch.bfloat16 or scale.shape != (x.shape[0],1)
                        or not torch.all(torch.isfinite(scale) & (scale > 0))):
                    raise ValueError(f"bad projection {name}")
                codes = packed.view(torch.uint8).bitwise_xor(128).view(torch.int8)
                if codes.shape != x.shape:
                    raise ValueError("wrong packed shape")
                sums[i] += (x - codes * scale.float()).square().sum(dtype=torch.float64).item()
        if any(controls):
            raise ValueError("unexpected W8 tensors")
    if matrices != 252 or count != 3633315840:
        raise ValueError("incomplete Qwen3-4B projection set")
    return dict(files=manifests, matrices=matrices, weights=count, squared_error=sums,
                relative_reduction=1-sums[1]/sums[0])


if __name__ == "__main__":
    print(json.dumps(check(*map(Path, sys.argv[1:])), indent=2))
