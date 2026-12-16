"""Validate repeated CUDA probe receipts and derive useful-byte and math rates."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median

from bf16_capacity import tensors

M, K, LAYERS = 19456, 2560, 36
TILES = M*K//256
SHAPES = {
    "gemm": [(6144, 2560), (2560, 4096), (19456, 2560), (2560, 9728)],
    "scratchless": [(6144, 2048), (2048, 2048), (16384, 2048), (2048, 8192),
                    (4096, 1024), (1024, 2048), (6144, 1024), (1024, 3072)],
}


def expected():
    keys = {("scan", M, K, 0, 256), ("gemm", 4096, 4096, 4096, 0)}
    keys.update(("gate", M, K, width, threads)
                for width in (1, 4) for threads in (32, 64, 128, 256))
    keys.update((op, m, k, n, 0) for op, shapes in SHAPES.items()
                for m, k in shapes for n in (128, 512, 1024))
    return keys


def parse(text, digest):
    lines = iter(text.splitlines())
    gpu = next(lines)
    if not gpu.startswith("gpu 12 0 "):
        raise ValueError("expected SM120")
    flags = []
    for layer in range(LAYERS):
        tag, index, raw, tiles = next(lines).split()
        if (tag, int(index), int(tiles)) != ("fallback", layer, TILES) or not 0 <= int(raw) <= TILES:
            raise ValueError("invalid fallback count")
        flags.append(int(raw))
    if next(lines) != "mismatch 0":
        raise ValueError("block variant differs from production launch")
    keys = expected()
    samples = defaultdict(list)
    for p in range(8):
        if next(lines) != f"pass {p}":
            raise ValueError("invalid order")
        missing = keys.copy()
        for _ in keys:
            name, m, k, n, threads, time = next(lines).split()
            key = name, int(m), int(k), int(n), int(threads)
            us = float(time)
            if key not in missing or not isfinite(us) or us <= 0:
                raise ValueError("invalid timing or shape")
            missing.remove(key)
            if p:
                samples[key].append(us)
    if list(lines) != [f"weights {digest}"]:
        raise ValueError("checkpoint mismatch or trailing data")
    return (gpu, flags), {key: median(series) for key, series in samples.items()}


def report(root, model):
    digest = sha256()
    for data in tensors(model):
        digest.update(data)
    a, b = [parse((root/name).read_text(), digest.hexdigest()) for name in ("first.txt", "second.txt")]
    if a[0] != b[0]:
        raise ValueError("device or fallback counts differ")
    gpu, flags = a[0]
    raw = sum(flags)/(LAYERS*TILES)
    print(gpu, "fallback", sum(flags), raw)
    for key in sorted(a[1]):
        op, m, k, n, threads = key
        if op == "gate":
            # Each fallback tile fetches the fourth word from 32 lanes.
            amount, unit = TILES*(97*4+raw*128)/1e3, "GB/s"
        elif op == "scan":
            amount, unit = M*K*2/1e3, "GB/s"
        else:
            amount, unit = 2*m*k*n/1e6, "TFLOP/s"
        times = [r[1][key] for r in (a, b)]
        print(*key, "us", *(round(t, 2) for t in times), unit, *(round(amount/t, 2) for t in times))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", type=Path)
    report(**vars(parser.parse_args()))
