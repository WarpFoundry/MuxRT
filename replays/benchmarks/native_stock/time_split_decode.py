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


def compare(libraries, lengths, stream):
    batch = len(lengths)
    q = torch.randn((batch, 32, 128))
    k, v = [torch.randn((128, 16, 8, 128), dtype=torch.bfloat16) for _ in range(2)]
    ids = torch.randperm(128, dtype=torch.int32).view(2, 64)
    pos = torch.tensor([[i*64, n-1] for i, n in enumerate(lengths)], dtype=torch.int32)
    current = [torch.randn((batch, 8, 128)) for _ in range(2)]
    parts = torch.empty((batch, 8, 32, 132))
    output = torch.empty_like(q)
    args = [x.data_ptr() for x in (pos, ids, q, *current, k, v, parts, output)]
    args.extend((stream.cuda_stream, batch))
    graphs = {}
    reference = None
    for name, run in libraries.items():
        output.fill_(float("nan"))
        if run(*args):
            raise RuntimeError(f"CUDA error in {name}")
        if reference is None:
            reference = output.clone()
        elif not torch.equal(reference, output):
            raise ValueError(f"attention output changed at {lengths}")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(36):
                if run(*args):
                    raise RuntimeError(f"capture error in {name}")
        graphs[name] = graph
        graph.replay()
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
    args = parser.parse_args()
    torch.set_default_device("cuda")
    torch.manual_seed(111)
    libs = {name: kernel(path) for name, path in vars(args).items()}
    cases = [(128,), (1024,), (15, 124), (123, 257), (512, 512), (512, 513), (960, 960)]
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        print(json.dumps([compare(libs, lengths, stream) for lengths in cases]))
