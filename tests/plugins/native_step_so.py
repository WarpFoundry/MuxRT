"""Compile the CUDA step-program worker (step_so_worker.cpp) with a toy step .so and drive it.

The toy program has no device code, but the worker always serves from the private CUDA pool,
so this runs on the first visible NVIDIA GPU. It checks the load receipt, the per-tick
prefill/decode protocol, the logits dump, and that a wrong library, model or grant fails at load.
"""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

from tests.harness.service import ROOT
from tests.plugins.native_step_program import cuda_domain, session

VOCAB = 97
MASK = (1 << 64) - 1


def reference(sequence):
    h = 1469598103934665603
    for t in sequence:
        h = ((h ^ t) * 1099511628211) & MASK
    row = [float(((h + i * 2654435761) & MASK) % 1000) / 100 for i in range(VOCAB)]
    return row, max(range(VOCAB), key=lambda i: (row[i], -i))


def write_program(directory, so, model, state_mib, digest=None):
    directory.mkdir(exist_ok=True)
    (directory / "toy.so").write_bytes(so.read_bytes())
    real = "sha256:" + hashlib.sha256(so.read_bytes()).hexdigest()
    (directory / "program.json").write_text(json.dumps({
        "abi": 1, "format": "muxrt.step.cuda-so", "builder": "fixture", "builder_version": "1",
        "fingerprint": "sha256:" + "0" * 64, "source_digest": "sha256:" + "1" * 64,
        "state_spec_digest": "sha256:" + "2" * 64, "buckets": [1, 16], "files": ["toy.so"],
        "library": "toy.so", "library_digest": digest or real,
        "options": {"vocab": VOCAB, "state_mib": state_mib},
        "model": {"bytes": model.stat().st_size},
    }))


def run(exe, root, domain, model, request=None):
    prepare = {"op": "prepare_fixed_pool", "domain": domain, "peak_mib": 1024, "outside_pool_mib": 128}
    load = {"op": "load", "plan": {"options": {"entry": str(exe), "program": "program", "model": str(model)}}}
    messages = [{"op": "hello"}, prepare, load]
    if request:
        messages += [{"op": "fixed_ready", "peak_mib": {domain: 1024}},
                     {"op": "open", "request": {"id": "r", "task": "generate", "input": request}}]
        messages += [{"op": "tick", "id": "r"}] * request.get("max_tokens", 1)
    return session(exe, messages + [{"op": "unload"}])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-include", required=True)
    parser.add_argument("--cuda", required=True, help="CUDA toolkit root holding include/ and lib/")
    args = parser.parse_args()
    cuda = Path(args.cuda)
    lib = cuda / ("lib64" if (cuda / "lib64").exists() else "lib")
    include = ["-I", ROOT / "src/platform/native/include"]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        so, exe, model = root / "toy-build.so", root / "worker", root / "model.bin"
        subprocess.run(["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                        "-fvisibility=hidden", *include, ROOT / "tests/fixtures/step_program/toy_step.cpp",
                        "-o", so], check=True)
        subprocess.run(["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-DMUXRT_CUDA", *include,
                        "-I", ROOT / "src/plugins/devices/cuda/native/include", "-I", args.json_include,
                        "-I", cuda / "include", f"-Wl,-rpath,{lib}", "-L", lib,
                        ROOT / "src/plugins/devices/cuda/native/step_so_worker.cpp", "-o", exe,
                        "-l:libcudart.so.13", "-ldl", "-lcrypto"], check=True)
        model.write_bytes(b"toy model")
        domain = cuda_domain()
        program = root / "program"

        prompt, max_tokens, dump = [3, 1, 4, 1, 5], 4, root / "logits.f32"
        write_program(program, so, model, 8)
        replies = run(exe, root, domain, model,
                      {"tokens": prompt, "max_tokens": max_tokens, "logits_path": str(dump)})
        hello, _, loaded, ready, opened, *ticks, _ = replies
        assert hello["ok"]["abi"] == 1 and "ok" in ready and "ok" in opened, replies
        receipt = loaded["ok"]["program"]
        memory = receipt["memory"]
        assert receipt["vocab"] == VOCAB and receipt["library"] == "toy.so", receipt
        assert memory["used_bytes"] >= 8 << 20 and memory["high_water_bytes"] <= memory["grant_bytes"], memory
        phases = [t["ok"]["phase"] for t in ticks]
        assert phases == ["prefill"] + ["decode"] * (max_tokens - 1), phases
        assert all(t["ok"]["output"] is None for t in ticks[:-1]), ticks

        sequence, tokens, rows = list(prompt), [], []
        for _ in range(max_tokens):
            row, token = reference(sequence)
            rows.append(row)
            tokens.append(token)
            sequence.append(token)
        output = ticks[-1]["ok"]["output"]
        assert output["tokens"] == tokens, (output["tokens"], tokens)
        dumped = struct.unpack(f"<{VOCAB * max_tokens}f", dump.read_bytes())
        expected = [v for row in rows for v in row]
        assert max(abs(a - b) for a, b in zip(dumped, expected)) < 1e-5

        # Requests outside the vocabulary or wider than every bucket are refused at open.
        for bad in ({"tokens": [VOCAB], "max_tokens": 1}, {"tokens": [1] * 17, "max_tokens": 1}):
            refused = run(exe, root, domain, model, bad)[4]
            assert "error" in refused, refused

        # A library, model or grant that does not match fails at load.
        write_program(program, so, model, 8, digest="sha256:" + "f" * 64)
        assert "library_digest" in run(exe, root, domain, model)[2]["error"]
        write_program(program, so, model, 8)
        other = root / "other.bin"
        other.write_bytes(b"another model")
        assert "not the one the program was built for" in run(exe, root, domain, other)[2]["error"]
        write_program(program, so, model, 4096)
        assert "does not fit the grant" in run(exe, root, domain, model)[2]["error"]
    print(f"native step so: ok ({memory['used_bytes']} of {memory['grant_bytes']} grant bytes held)")


if __name__ == "__main__":
    main()
