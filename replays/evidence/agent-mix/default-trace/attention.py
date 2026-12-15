"""Replay captured Q/K/V through the public CUDA span kernel, layer by layer."""
import ctypes as ct
import json
from pathlib import Path
import sys

import numpy as np
import torch


def compare(root):
    run = ct.CDLL(str(root/"attention.so")).run
    run.argtypes = [ct.c_void_p]*6
    pos = torch.zeros((192, 2), device="cuda", dtype=torch.int32)
    pos[:, 1] = torch.arange(192)
    ids = torch.arange(12, device="cuda", dtype=torch.int32)
    mismatches = []
    for i in range(36):
        def read(name, heads):
            data = np.fromfile(root/"reference"/f"{i}-{name}", np.float32)
            return torch.tensor(data.reshape(192, heads, 128), device="cuda")

        q, ref = read("q", 32), read("a", 32)
        k, v = read("k", 8).bfloat16(), read("v", 8).bfloat16()
        out = torch.full_like(q, float("nan"))
        torch.cuda.synchronize()
        if run(*(x.data_ptr() for x in (pos, ids, q, k, v, out))):
            raise RuntimeError("span launch failed")
        torch.cuda.synchronize()
        mismatches.append(int((out.bfloat16().float() != ref).sum()))
    return mismatches


if __name__ == "__main__":
    results = compare(Path(sys.argv[1]).resolve())
    print(json.dumps(results))
    if any(results):
        raise SystemExit("BF16 attention output changed")
