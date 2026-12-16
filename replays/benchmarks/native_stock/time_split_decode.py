"""Compare two split_decode.cu builds using repeated CUDA graph replays."""
import argparse
import ctypes
import json
from pathlib import Path
from statistics import median

import torch


def kernel(path):
    run = ctypes.CDLL(str(path.resolve())).decode
    run.argtypes = [ctypes.c_void_p]*10 + [ctypes.c_uint]
    return run


def compare(libraries, lengths, stream, *, verify_only=False):
    batch = len(lengths)
    q = torch.randn((batch, 32, 128))
    slots = max(2, batch)
    k, v = [torch.randn((slots*64, 16, 8, 128), dtype=torch.bfloat16) for _ in range(2)]
    ids = torch.randperm(slots*64, dtype=torch.int32).view(slots, 64)
    pos = torch.tensor([[i*64, n-1] for i, n in enumerate(lengths)], dtype=torch.int32)
    current = [torch.randn((batch, 8, 128)) for _ in range(2)]
    pages = ids[torch.arange(batch), pos[:, 1] // 16]
    offsets = pos[:, 1] % 16
    expected = [k.clone(), v.clone()]
    for pool, data in zip(expected, current):
        pool[pages, offsets] = data.bfloat16()
    parts = torch.empty((batch, 8, 32, 132))
    output = torch.empty_like(q)
    args = [x.data_ptr() for x in (pos, ids, q, *current, k, v, parts, output)]
    args.extend((stream.cuda_stream, batch))
    graphs = {}
    reference = None
    for name, run in libraries.items():
        k[pages, offsets] = v[pages, offsets] = float("nan")
        output.fill_(float("nan"))
        if run(*args):
            raise RuntimeError(f"CUDA error in {name}")
        if any(not torch.equal(pool.view(torch.int16), want.view(torch.int16)) for pool, want in zip((k, v), expected)):
            raise ValueError(f"incorrect KV page update in {name} at {lengths}")
        if not torch.isfinite(output).all():
            raise ValueError(f"invalid attention output in {name} at {lengths}")
        if reference is None:
            reference = output.clone()
        elif not torch.equal(reference.view(torch.int32), output.view(torch.int32)):
            raise ValueError(f"attention output changed at {lengths}")
        if verify_only:
            continue
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(36):
                if run(*args):
                    raise RuntimeError(f"capture error in {name}")
        graphs[name] = graph
        graph.replay()
    if verify_only:
        return
    samples = {name: [] for name in graphs}
    for i in range(12):
        for name in list(graphs)[::1 if i%2 else -1]:
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            for _ in range(12):
                graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end)/12)
    return dict(lengths=lengths, median_ms={k: median(v) for k, v in samples.items()}, samples_ms=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--wide", action="store_true", help="also test three and four independent sequences")
    parser.add_argument("--sweep", action="store_true", help="verify shuffled KV updates at all 1024 lengths")
    args = parser.parse_args()
    torch.set_default_device("cuda")
    torch.manual_seed(111)
    libs = dict(baseline=kernel(args.baseline), candidate=kernel(args.candidate))
    cases = [(128,), (1024,), (15, 124), (123, 257), (512, 512), (512, 513), (960, 960)]
    if args.wide:
        cases.extend([(1, 16, 129), (128,)*4, (45, 489, 63, 666), (512,)*4, (960,)*4, (1024,)*4])
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        if args.sweep:
            for n in range(1, 1025):
                lengths = (n, 1025-n, (n+126)%1024+1, (n+510)%1024+1)
                compare(libs, lengths, stream, verify_only=True)
            print(json.dumps(dict(lengths_per_slot=1024, slots=4, output_elements=1024*4*32*128)))
        else:
            print(json.dumps([compare(libs, lengths, stream) for lengths in cases]))
