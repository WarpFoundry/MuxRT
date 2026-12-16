"""GPU oracle for bf16_experts.cuh. Optional local fixture uses only tensor data."""
import ctypes as ct
import json
import os
import statistics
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
    minimum = ids.numel() * (m + h) * 2
    grouped = (len(x) >= 16 and e <= 256 and 4 * e <= ids.numel() <= 4096
               and h % 64 == m % 64 == 0)
    assert size == minimum + (4 + 2 * ids.numel() + 8 * ((ids.numel() + 7) // 8 + e) if grouped else 0)
    scratch = torch.full((size + 32,), 123, dtype=torch.uint8)
    y = torch.empty_like(x)
    args = [v.data_ptr() for v in (ids, weights, x, *matrices, y, scratch[16:])]
    stream = torch.cuda.current_stream().cuda_stream
    assert lib.run(shape, *args, minimum - 1, stream) == 1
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
        if grouped:
            first = y.clone()
            graph.replay()
            torch.testing.assert_close(y, first, atol=0, rtol=0)
        if len(x) <= 8:
            # Pad past the interleaved dispatch range to exercise the original
            # direct projection and separate weighted reduction on identical rows.
            padded = Shape(9, ids.shape[1], e, h, m, limit)
            size9 = lib.workspace(padded)
            pad = (0, 0, 0, 9 - len(x))
            other = torch.empty((9, h), dtype=x.dtype)
            buffers = (F.pad(ids, pad, value=-1), F.pad(weights, pad), F.pad(x, pad),
                       *matrices, other, torch.empty(size9, dtype=torch.uint8))
            assert lib.unbound(padded, *(v.data_ptr() for v in buffers), size9, stream) == 0
            torch.testing.assert_close(y, other[:len(x)], atol=0, rtol=0)
        elif not grouped:
            other = torch.empty_like(y)
            baseline = [*args[:-2], other.data_ptr(), args[-1]]
            assert lib.unbound(shape, *baseline, minimum, stream) == 0
            torch.testing.assert_close(y, other, atol=0, rtol=0)
        expected = reference(x, ids, weights, matrices, limit)
        delta = (y.float() - expected.float()).norm()
        relative = delta / expected.float().norm().clamp_min(1e-12)
        print(f"{len(x)=} {e=} {case=} relative L2 {relative.item():.6g}")
        assert relative.item() < 0.005
        if case == 2:
            assert not y.count_nonzero()
        if grouped:
            scratch[16 + minimum:].fill_(123)
            assert lib.run(shape, *args, minimum, stream) == 0
            assert (scratch[16 + minimum:] == 123).all()
            direct = (y.float() - expected.float()).norm()
            assert direct / expected.float().norm().clamp_min(1e-12) < 0.005
        assert (scratch[:16] == 123).all() and (scratch[-16:] == 123).all()


def replay_us(graph):
    for _ in range(10):
        graph.replay()
    times = []
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(7):
        start.record()
        for _ in range(100):
            graph.replay()
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop) * 10)
    return statistics.median(times)


def profile_dispatch(lib):
    # Compare the same reduction with and without the device L2 hint.
    stream = torch.cuda.current_stream()
    for n, k, e, h, m in [(15, 1, 4, 1024, 3072), (32, 4, 64, 1536, 512),
                           (32, 8, 128, 1024, 256), (192, 1, 3, 1024, 3072),
                           (192, 2, 16, 768, 512), (192, 4, 8, 2048, 1024)]:
        shape = Shape(n, k, e, h, m, 0)
        size = lib.workspace(shape)
        assert (size == 2*n*k*(h+m)) == (n*k < 4*e or n < 16)
        ids = torch.rand(n, e).argsort()[:, :k].contiguous().int()
        scores = torch.rand(n, k)
        x = torch.randn(n, h, dtype=torch.bfloat16)
        matrices = torch.randn(3, e, h*m, dtype=torch.bfloat16)
        scratch = torch.empty(size, dtype=torch.uint8)
        outputs = [torch.empty_like(x) for _ in range(2)]
        graphs = [torch.cuda.CUDAGraph() for _ in outputs]
        for graph, run, y in zip(graphs, (lib.unbound, lib.run), outputs):
            args = [v.data_ptr() for v in (ids, scores, x, *matrices, y, scratch)]
            with torch.cuda.graph(graph, stream=stream):
                assert run(shape, *args, size, stream.cuda_stream) == 0
            graph.replay()
        torch.testing.assert_close(*outputs, atol=0, rtol=0)
        times = [round(replay_us(graphs[i]), 2) for i in (0, 1, 1, 0)]
        print(f"dispatch {n=} {k=} {e=} {h=} {m=} unbound/bound/bound/unbound us {times}")


def check_router(lib, matrices, x, router, bias, k, mode, normalize, scale=1., limit=0.):
    e, m, h = matrices[0].shape
    shared = e - len(router)
    shape = Shape(len(x), k + shared, e, h, m, limit)
    ids = torch.empty(len(x), shape.slots, dtype=torch.int32)
    weights = torch.empty_like(ids, dtype=torch.float32)
    y = torch.empty_like(x)
    scratch = torch.empty(lib.workspace(shape), dtype=torch.uint8)
    stream = torch.cuda.current_stream().cuda_stream
    assert lib.prepare() == 0
    route = [x.data_ptr(), router.data_ptr(), bias.data_ptr() if bias is not None else None,
             ids.data_ptr(), weights.data_ptr(), stream]
    run = [v.data_ptr() for v in (ids, weights, x, *matrices, y, scratch)]
    assert lib.route(True, shape, mode, shape.slots, normalize, scale, *route) == 1
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        assert lib.route(True, shape, mode, shared, normalize, scale, *route) == 0
        assert lib.run(shape, *run, scratch.numel(), stream) == 0
    if os.getenv("MUXRT_PROFILE_EXPERTS"):
        routing = torch.cuda.CUDAGraph()
        with torch.cuda.graph(routing, stream=torch.cuda.current_stream()):
            assert lib.route(True, shape, mode, shared, normalize, scale, *route) == 0
        narrow = torch.cuda.CUDAGraph()
        with torch.cuda.graph(narrow, stream=torch.cuda.current_stream()):
            assert lib.route(False, shape, mode, shared, normalize, scale, *route) == 0
        experts = torch.cuda.CUDAGraph()
        with torch.cuda.graph(experts, stream=torch.cuda.current_stream()):
            assert lib.run(shape, *run, scratch.numel(), stream) == 0
        direct = torch.cuda.CUDAGraph()
        with torch.cuda.graph(direct, stream=torch.cuda.current_stream()):
            assert lib.run(shape, *run, 2 * ids.numel() * (m + h), stream) == 0
        print(f"{len(x)=} {e=} us default={replay_us(narrow):.2f} "
              f"route={replay_us(routing):.2f} "
              f"direct={replay_us(direct):.2f} experts={replay_us(experts):.2f} combined={replay_us(graph):.2f}")
    errors = []
    for case in range(3):
        if case == 1:
            x.neg_()
        elif case == 2:
            x.zero_()
        graph.replay()
        logits = F.linear(x.float(), router.float())
        if mode == 0:
            scores, rank = logits.softmax(-1), logits
        else:
            scores = logits.sigmoid() if mode == 1 else F.softplus(logits).sqrt()
            rank = scores if bias is None else scores + bias
        selected = rank.argsort(descending=True, stable=True)[:, :k]
        values = scores.gather(1, selected)
        if normalize:
            values /= values.sum(1, keepdim=True) + 1e-20
        extra = torch.arange(len(router), e).expand(len(x), -1)
        expected_ids = torch.cat((selected, extra), 1)
        expected_weights = F.pad(values * scale, (0, shared), value=1)
        torch.testing.assert_close(ids, expected_ids.int(), rtol=0, atol=0)
        torch.testing.assert_close(weights, expected_weights, rtol=1e-5, atol=1e-6)
        baseline_ids, baseline_weights = torch.empty_like(ids), torch.empty_like(weights)
        assert lib.route(False, shape, mode, shared, normalize, scale, *route[:3],
                         baseline_ids.data_ptr(), baseline_weights.data_ptr(), stream) == 0
        torch.testing.assert_close(ids, baseline_ids, rtol=0, atol=0)
        torch.testing.assert_close(weights, baseline_weights, rtol=0, atol=0)
        ref = reference(x, expected_ids, expected_weights, matrices, limit)
        error = (y.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)
        assert error.item() < 0.005
        errors.append(error.item())
    print(f"route {len(x)=} {e=} {k=} {mode=} {normalize=} max relative L2 {max(errors):.6g}")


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
            check_router(lib, matrices, x.clone(), read("gate.weight"), read("gate.bias"),
                         cfg["num_experts_per_tok"], 2, cfg["norm_topk_prob"],
                         cfg["routed_scaling_factor"], cfg["swiglu_limit"])
            scores = F.softplus(F.linear(x.float(), read("gate.weight").float())).sqrt()
            ids = (scores + read("gate.bias").float()).topk(cfg["num_experts_per_tok"]).indices
            weights = scores.gather(1, ids)
            weights *= cfg["routed_scaling_factor"] / (weights.sum(1, keepdim=True) + 1e-20)
            check(lib, matrices, x, F.pad(ids, (0, 1), value=e),
                  F.pad(weights, (0, 1), value=1), cfg["swiglu_limit"])


def check_storage(lib):
    ptr = ct.c_void_p
    lib.encode.argtypes = [Shape, ptr, ptr, ptr, ptr, ct.c_size_t, ptr, ptr]
    lib.packed.argtypes = lib.run.argtypes + [ptr, ct.c_uint64]
    lib.reuse_tiles.argtypes = [Shape, ct.c_uint64]
    stream = torch.cuda.current_stream().cuda_stream
    e, h, m = 3, 256, 512
    count = e * h * m
    size = 3 * count // 256
    index = torch.full((size + 1,), 77, dtype=torch.int32)
    restored = torch.empty(count, dtype=torch.int16)
    matrices = torch.randn(3, count, dtype=torch.bfloat16)
    shape = Shape(1, 1, e, h, m, 0)

    def encode(values):
        args = [v.data_ptr() for v in values] + [index.data_ptr()]
        assert lib.encode(shape, *args, size*4-1, restored.data_ptr(), stream) == 1
        assert lib.encode(shape, *args, size*4, restored.data_ptr(), stream) == 0
        assert index[-1].item() == 77

    bits = torch.arange(count, dtype=torch.int32).short()
    bits[0], bits[256] = 2048, 2305
    special = matrices.clone()
    special[0].view(torch.int16).copy_(bits)
    encode(special)
    assert index[:2].tolist() == [0x00010001, -1]
    assert torch.equal(restored, bits)
    compressed = matrices.clone()
    encode(compressed)
    assert torch.equal(restored, matrices[0].view(torch.int16))

    layer_bytes = matrices.numel() * matrices.element_size()
    boundary = Shape(24, 1, e, h, m, 0)
    assert not lib.reuse_tiles(boundary, 0)
    assert not lib.reuse_tiles(boundary, layer_bytes)
    assert lib.reuse_tiles(boundary, layer_bytes - 1)
    assert not lib.reuse_tiles(Shape(23, 1, e, h, m, 0), layer_bytes - 1)
    for n, k in [(1, 1), (4, 2), (9, 1), (23, 1), (24, 1), (33, 2), (127, 3)]:
        shape = Shape(n, k, e, h, m, 0.5)
        ids = torch.zeros(n, k, dtype=torch.int32)
        weights = torch.rand(n, k)
        x = torch.randn(n, h, dtype=torch.bfloat16)
        grant = lib.workspace(shape)
        scratch = torch.empty(grant, dtype=torch.uint8)
        expected, actual = torch.empty_like(x), torch.empty_like(x)

        def args(stacks, out):
            return [v.data_ptr() for v in (ids, weights, x, *stacks, out, scratch)]

        plain = args(matrices, expected)
        # Simulate a small L2 even on GPUs where this fixture fits in cache.
        for stacks, meta in [(matrices, None), (compressed, index.data_ptr())]:
            candidate = args(stacks, actual)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                assert lib.packed(shape, *candidate, grant, stream, meta, layer_bytes - 1) == 0
            # Vary the live prefix and move expert boundaries across windows.
            for high in (1, e + 1, e, 1):
                ids.random_(-1 if high > e else 0, high)
                actual.fill_(float("nan"))
                graph.replay()
                assert lib.unbound(shape, *plain, grant, stream) == 0
                assert torch.equal(actual, expected)


def main():
    lib = ct.CDLL(sys.argv[1])
    lib.workspace.argtypes = [Shape]
    lib.workspace.restype = ct.c_size_t
    lib.prepare.argtypes = []
    lib.route.argtypes = [ct.c_bool, Shape, ct.c_uint, ct.c_uint, ct.c_bool, ct.c_float] + [ct.c_void_p] * 6
    lib.run.argtypes = [Shape] + [ct.c_void_p] * 8 + [ct.c_size_t, ct.c_void_p]
    lib.unbound.argtypes = lib.run.argtypes
    lib.path.argtypes = [Shape, ct.c_size_t, ct.c_uint64]
    assert lib.bind_experts() == 0
    linear, interleaved, grouped = range(3)
    # Gate/up limits one shape, down limits the other. Test the exact
    # hardware boundary without requiring multiple physical GPUs.
    for h, m in [(1536, 512), (512, 3072)]:
        shape = Shape(32, 4, 64, h, m, 0)
        grant = lib.workspace(shape)
        threshold = 4 * max((16*64 + 128)*h, (8*64 + 128)*m)
        assert lib.path(shape, grant, threshold-1) == linear
        assert lib.path(shape, grant, threshold) == interleaved
    shape = Shape(32, 4, 16, 128, 64, 0)
    assert lib.path(shape, lib.workspace(shape), 0) == grouped
    minimum = 2 * 32 * 4 * (128 + 64)
    assert lib.path(shape, minimum, 0) == linear
    assert lib.path(shape, minimum, 1 << 20) == interleaved
    for h, m in [(524288, 8), (8, 524288)]:
        shape = Shape(1, 1, 1, h, m, 0)
        assert lib.path(shape, lib.workspace(shape), 1 << 30) == linear
    assert not lib.workspace(Shape(1, 1, 1, 7, 8, 0))
    assert not lib.workspace(Shape(2**31, 8, 2, 256, 128, 0))
    torch.manual_seed(17)
    torch.set_default_device("cuda")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.cuda.stream(torch.cuda.Stream()):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            check_storage(lib)
        if os.getenv("MUXRT_PROFILE_EXPERTS"):
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                profile_dispatch(lib)
        def rand(*shape):
            return torch.randn(*shape, dtype=torch.bfloat16)
        for limit in (0, 0.25):
            check(lib, [rand(7, 72, 120), rand(7, 72, 120), rand(7, 120, 72)],
                  rand(19, 120), torch.randint(7, (19, 3)), torch.rand(19, 3), limit)
        if len(sys.argv) > 2:
            fixture(lib, Path(sys.argv[2]))
        for mode, count, shared, k in [(0, 256, 0, 8), (1, 37, 2, 3), (2, 7, 0, 7)]:
            e = count + shared
            matrices = [rand(e, 24, 40), rand(e, 24, 40), rand(e, 40, 24)]
            for normalize in (True, False):
                check_router(lib, matrices, rand(9, 40), rand(count, 40) * 0.125,
                             torch.randn(count) if mode else None, k, mode, normalize, 1.5)

        # Shared, distinct and invalid experts, with graph replay changing IDs.
        for n, k in [(1, 1), (4, 1), (4, 4), (8, 8), (8, 9)]:
            ids = (torch.arange(n * k).reshape(n, k) // 2) % 11
            check(lib, [rand(11, 264, 520), rand(11, 264, 520), rand(11, 520, 264)],
                  rand(n, 520), ids, torch.rand(n, k), 0.5)

        for n, k in [(9, 1), (15, 4), (32, 4), (64, 2)]:
            ids = torch.rand(n, 64).argsort()[:, :k].contiguous()
            check(lib, [rand(64, 128, 256), rand(64, 128, 256), rand(64, 256, 128)],
                  rand(n, 256), ids, torch.rand(n, k), 0.25)

        # Boundary, sparse, partial-tile and full-capacity batches.
        for n, e, k in [(15, 4, 2), (16, 8, 2), (31, 16, 2), (33, 16, 3),
                        (1024, 256, 4), (1025, 8, 4)]:
            ids = torch.arange(n * k).reshape(n, k) % (e + 1)
            check(lib, [rand(e, 64, 128), rand(e, 64, 128), rand(e, 128, 64)],
                  rand(n, 128), ids, torch.rand(n, k), 0.5)


if __name__ == "__main__":
    main()
