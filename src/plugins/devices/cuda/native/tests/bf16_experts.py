"""GPU oracle for bf16_experts.cuh. Optional local fixture uses only tensor data."""
import ctypes as ct
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


class Shape(ct.Structure):
    _fields_ = [(key, ct.c_uint) for key in
                ("tokens", "slots", "experts", "hidden", "intermediate")] + [
                    ("limit", ct.c_float)]


def reference(x, ids, weights, matrices, limit):
    gate, up, down = matrices
    result = torch.zeros_like(x, dtype=torch.float)
    for i in range(len(gate)):
        rows, cols = torch.where(ids == i)
        if not rows.numel():
            continue
        a = F.linear(x[rows], gate[i]).float()
        b = F.linear(x[rows], up[i]).float()
        if limit:
            a, b = a.clamp(-limit, limit), b.clamp(-limit, limit)
        out = F.linear((F.silu(a) * b).bfloat16(), down[i])
        result.index_add_(0, rows, out.float() * weights[rows, cols, None])
    return result.bfloat16()


def check(lib, matrices, x, ids, weights, limit):
    e, m, h = matrices[0].shape
    ids = ids.int().contiguous()
    weights = weights.float().contiguous()
    shape = Shape(*ids.shape, e, h, m, limit)
    size = lib.workspace(shape)
    assert size == ids.numel() * (m + h) * 2
    scratch = torch.full((size + 32,), 123, dtype=torch.uint8)
    y = torch.empty_like(x)
    args = [v.data_ptr() for v in (ids, weights, x, *matrices, y, scratch[16:])]
    stream = torch.cuda.current_stream().cuda_stream
    assert lib.run(shape, *args, size - 1, stream) == 1
    assert lib.run(shape, *args, size, stream) == 0
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        assert lib.run(shape, *args, size, stream) == 0
    for case in range(3):
        if case == 1:
            ids.fill_(0)
            ids[::2, 0] = -1
            weights.uniform_(-1, 1)
            x.neg_()
        elif case == 2:
            ids.fill_(e)
        graph.replay()
        expected = reference(x, ids, weights, matrices, limit)
        delta = (y.float() - expected.float()).norm()
        relative = delta / expected.float().norm().clamp_min(1e-12)
        print(f"{len(x)=} {e=} {case=} relative L2 {relative.item():.6g}")
        assert relative.item() < 0.005
        if case == 2:
            assert not y.count_nonzero()
        assert (scratch[:16] == 123).all() and (scratch[-16:] == 123).all()


def fixture(lib, folder):
    from safetensors import safe_open
    cfg = json.loads((folder / "config.json").read_text())["text_config"]
    e = cfg["n_routed_experts"]
    with safe_open(folder / "model.safetensors", framework="pt", device=0) as f:
        def read(name):
            return f.get_tensor("layers.0.ffn." + name)
        names = [f"experts.{i}" for i in range(e)] + ["shared_experts"]
        matrices = [torch.stack([read(f"{name}.w{i}.weight") for name in names])
                    for i in (1, 3, 2)]
        assert all(v.dtype == torch.bfloat16 for v in matrices)
        for n in (1, 97):
            x = torch.randn(n, cfg["hidden_size"], dtype=torch.bfloat16)
            scores = F.softplus(F.linear(x.float(), read("gate.weight").float())).sqrt()
            ids = (scores + read("gate.bias").float()).topk(cfg["num_experts_per_tok"]).indices
            weights = scores.gather(1, ids)
            weights *= cfg["routed_scaling_factor"] / (weights.sum(1, keepdim=True) + 1e-20)
            check(lib, matrices, x, F.pad(ids, (0, 1), value=e),
                  F.pad(weights, (0, 1), value=1), cfg["swiglu_limit"])


def main():
    lib = ct.CDLL(sys.argv[1])
    lib.workspace.argtypes = [Shape]
    lib.workspace.restype = ct.c_size_t
    lib.run.argtypes = [Shape] + [ct.c_void_p] * 8 + [ct.c_size_t, ct.c_void_p]
    assert not lib.workspace(Shape(1, 1, 1, 7, 8, 0))
    assert not lib.workspace(Shape(2**31, 8, 2, 256, 128, 0))
    torch.manual_seed(17)
    torch.set_default_device("cuda")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.cuda.stream(torch.cuda.Stream()):
        def rand(*shape):
            return torch.randn(*shape, dtype=torch.bfloat16)
        for limit in (0, 0.25):
            check(lib, [rand(7, 72, 120), rand(7, 72, 120), rand(7, 120, 72)],
                  rand(19, 120), torch.randint(7, (19, 3)), torch.rand(19, 3), limit)
        if len(sys.argv) > 2:
            fixture(lib, Path(sys.argv[2]))


if __name__ == "__main__":
    main()
