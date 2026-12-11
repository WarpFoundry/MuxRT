"""The Transformers worker's sampler draws the same tokens as muxrt/sampling.hpp.

Compiles a small driver around the native `Sampler`, feeds both implementations the same
float32 logits rows and seeds, and requires identical token sequences. Rows are quantized so
equal logits occur and the tie rules are exercised. Also checks request validation.
"""

import importlib.util
import random
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from tests.harness.service import ROOT

SKIP = 77
DRIVER = r"""
#include <muxrt/sampling.hpp>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char** argv) {
    muxrt::SamplingParams p;
    p.temperature = std::strtod(argv[1], nullptr);
    p.top_k = (uint32_t) std::strtoul(argv[2], nullptr, 10);
    p.top_p = std::strtod(argv[3], nullptr);
    p.seed = std::strtoull(argv[4], nullptr, 10);
    const size_t vocab = std::strtoul(argv[5], nullptr, 10), rows = std::strtoul(argv[6], nullptr, 10);
    muxrt::Sampler sampler(p);
    std::vector<float> row(vocab);
    for (size_t r = 0; r < rows; ++r) {
        if (std::fread(row.data(), sizeof(float), vocab, stdin) != vocab) return 2;
        std::printf("%d\n", sampler.pick(row.data(), vocab));
    }
}
"""
CASES = [  # temperature, top_k, top_p, seed, vocab
    (0.7, 0, 1.0, 11, 1000), (1.3, 5, 1.0, 12, 1000), (0.9, 0, 0.6, 2**64 - 3, 1000),
    (2.0, 40, 0.8, 0, 1000), (1.0, 1000, 1.0, 7, 1000), (1.0, 5000, 0.95, 8, 1000),
    (0.05, 3, 0.01, 9, 1000), (5.0, 0, 1.0, 10, 151936), (0.8, 50, 0.9, 13, 151936),
    (1.0, 0, 0.9, 14, 151936), (0, 0, 1.0, 15, 1000),
]
ROWS = 24


def worker():
    spec = importlib.util.spec_from_file_location(
        "transformers_worker", ROOT / "src/plugins/llm/transformers/worker.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    if shutil.which("c++") is None:
        print("needs a C++ compiler (c++ not found)")
        sys.exit(SKIP)
    Sampler = worker().Sampler
    rng = random.Random(5)
    with tempfile.TemporaryDirectory() as tmp:
        source, exe = Path(tmp) / "driver.cpp", Path(tmp) / "driver"
        source.write_text(DRIVER)
        subprocess.run(["c++", "-std=c++17", "-O2", "-I", ROOT / "src/platform/native/include", source,
                        "-o", exe], check=True)
        for temperature, top_k, top_p, seed, vocab in CASES:
            rows = [[round(rng.gauss(0, 4), 1) for _ in range(vocab)] for _ in range(ROWS)]
            tensors = [torch.tensor(row, dtype=torch.float32) for row in rows]
            raw = b"".join(struct.pack(f"<{vocab}f", *t.tolist()) for t in tensors)
            native = subprocess.run([exe, repr(temperature), str(top_k), repr(top_p), str(seed), str(vocab),
                                     str(ROWS)], input=raw, capture_output=True, check=True).stdout.split()
            sampler = Sampler(temperature, top_k, top_p, seed)
            ours = [sampler.pick(t) for t in tensors]
            assert ours == [int(t) for t in native], (temperature, top_k, top_p, seed, vocab)
            if temperature >= 0.5 and top_p >= 0.5:  # near-greedy settings may never leave the argmax
                assert any(t != int(row.argmax()) for t, row in zip(ours, tensors)), "never left greedy"

    for bad in ({"temperature": -1}, {"temperature": float("nan")}, {"temperature": True},
                {"top_p": 0}, {"top_p": 1.5}, {"top_k": -1}, {"top_k": 2**31}, {"top_k": 1.0},
                {"seed": -1}, {"seed": 2**64}, {"seed": "1"}):
        try:
            Sampler.request(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")
    a, b = Sampler.request({"temperature": 1}), Sampler.request({"temperature": 1})
    assert a.state != b.state, "an absent seed must be random"


if __name__ == "__main__":
    main()
    print("transformers sampling: ok")
