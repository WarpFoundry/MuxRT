"""Compile the CUDA step-program worker (step_so_worker.cpp) with a toy step .so and drive it.

The toy program builds with and without the optional CUDA workspace extension,
so this runs on the first visible NVIDIA GPU. It checks the load receipt, the per-tick
prefill/decode protocol, the logits dump, seeded sampling against an independent reimplementation
of muxrt/sampling.hpp, stop_ids, and that a wrong library, model or grant fails at load.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

from tests.harness.service import ROOT
from tests.plugins.native_step_program import cuda_domain, session

SKIP = 77  # tests/__main__.py reports this exit status as a skip
VOCAB = 97
MASK = (1 << 64) - 1


def reference(sequence):
    h = 1469598103934665603
    for t in sequence:
        h = ((h ^ t) * 1099511628211) & MASK
    row = [float(((h + i * 2654435761) & MASK) % 1000) / 100 for i in range(VOCAB)]
    return row, max(range(VOCAB), key=lambda i: (row[i], -i))


def splitmix(state):
    state = (state + 0x9E3779B97F4A7C15) & MASK
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return state, z ^ (z >> 31)


def sample(row, state, temperature, top_k=0, top_p=1.0):
    """The draw muxrt/sampling.hpp defines, written out plainly."""
    top = max(row)
    weight = [math.exp((v - top) / temperature) for v in row]
    order = list(range(len(row)))
    if top_k or top_p < 1:
        order.sort(key=lambda i: (-row[i], i))
    if top_k:
        order = order[:top_k]
    if top_p < 1:
        kept = set(order)
        total = sum(weight[i] for i in range(len(row)) if i in kept)
        run = 0.0
        for n, i in enumerate(order):
            run += weight[i]
            if run >= top_p * total:
                order = order[:n + 1]
                break
    kept = 0.0
    for i in order:
        kept += weight[i]
    state, z = splitmix(state)
    u = (z >> 11) * 2.0 ** -53 * kept
    run = 0.0
    for i in order:
        run += weight[i]
        if run > u:
            return state, i
    return state, order[-1]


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


def run(exe, root, domain, model, request=None, ticks=None):
    prepare = {"op": "prepare_fixed_pool", "domain": domain, "peak_mib": 1024, "outside_pool_mib": 128}
    load = {"op": "load", "plan": {"options": {"entry": str(exe), "program": "program", "model": str(model)}}}
    messages = [{"op": "hello"}, prepare, load]
    if request:
        messages += [{"op": "fixed_ready", "peak_mib": {domain: 1024}},
                     {"op": "open", "request": {"id": "r", "task": "generate", "input": request}}]
        messages += [{"op": "tick", "id": "r"}] * (ticks or request.get("max_tokens", 1))
    return session(exe, messages + [{"op": "unload"}])


def build_worker(exe, cuda, json_include):
    lib = cuda / ("lib64" if (cuda / "lib64").exists() else "lib")
    include = ["-I", ROOT / "src/platform/native/include"]
    subprocess.run(["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-DMUXRT_CUDA", *include,
                    "-I", ROOT / "src/plugins/devices/cuda/native/include", "-I", json_include,
                    "-I", cuda / "include", f"-Wl,-rpath,{lib}", "-L", lib,
                    ROOT / "src/plugins/devices/cuda/native/step_so_worker.cpp", "-o", exe,
                    "-l:libcudart.so.13", "-ldl", "-lcrypto"], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-include", default=os.environ.get("MUXRT_JSON_INCLUDE", "/usr/include"),
                        help="directory holding nlohmann/json.hpp (default: $MUXRT_JSON_INCLUDE or /usr/include)")
    parser.add_argument("--cuda", default=os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda",
                        help="CUDA toolkit root holding include/ and lib/ (default: $CUDA_HOME, $CUDA_PATH or /usr/local/cuda)")
    args = parser.parse_args()
    cuda = Path(args.cuda)
    if not (cuda / "include/cuda_runtime.h").is_file():
        print(f"needs a CUDA toolkit at {cuda} (pass --cuda or set CUDA_HOME)")
        sys.exit(SKIP)
    if shutil.which("nvidia-smi") is None:
        print("needs an NVIDIA GPU (nvidia-smi not found)")
        sys.exit(SKIP)
    lib = cuda / ("lib64" if (cuda / "lib64").exists() else "lib")
    include = ["-I", ROOT / "src/platform/native/include"]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        so, exe, model = root / "toy-build.so", root / "worker", root / "model.bin"
        subprocess.run(["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                        "-fvisibility=hidden", *include, ROOT / "tests/fixtures/step_program/toy_step.cpp",
                        "-o", so], check=True)
        build_worker(exe, cuda, args.json_include)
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
        assert receipt["sequence_slots"] == 1 and "step_batch_abi" not in receipt
        assert "cuda_device_abi" not in receipt
        device = receipt["cuda_device"]
        assert device["sms"] > 0 and device["global_bytes"] >= receipt["memory"]["grant_bytes"]
        assert "cuda_workspace_abi" not in receipt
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

        prepare = dict(op="prepare_fixed_pool", domain=domain, peak_mib=1024, outside_pool_mib=128)
        options = dict(entry=str(exe), program="program", model=str(model))
        invalid = dict(op="load", plan=dict(options=options, step_batch=dict(generate=2)))
        rejected = session(exe, [prepare, invalid, dict(op="unload")])
        assert "step_batch exceeds program slots" in rejected[1]["error"]

        # The original ABI can append several prompt chunks without picking at every boundary.
        chunked = dict(op="load", plan=dict(options=options, chunk=2, context=8))
        request = dict(id="r", task="generate", input=dict(tokens=prompt, max_tokens=4, logits_path=str(dump)))
        replay = session(exe, [prepare, chunked, dict(op="open", request=request)] +
                         [dict(op="tick", id="r")]*6 + [dict(op="unload")])
        assert [t["ok"]["tokens"] for t in replay[3:-1]] == [0, 0, 1, 1, 1, 1]
        assert replay[-2]["ok"]["output"]["tokens"] == tokens
        assert struct.unpack(f"<{VOCAB * max_tokens}f", dump.read_bytes()) == dumped

        # Sampling reproduces the documented draw from the dumped rows and seed.
        cases = [{"temperature": 0.7, "seed": 11}, {"temperature": 1.3, "top_k": 5, "seed": 12},
                 {"temperature": 0.9, "top_p": 0.6, "seed": 2**64 - 3},
                 {"temperature": 2.0, "top_k": 40, "top_p": 0.8, "seed": 0}]
        sampled_any = False
        for params in cases:
            count = 12
            replies = run(exe, root, domain, model,
                          {"tokens": prompt, "max_tokens": count, "logits_path": str(dump), **params})
            got = replies[-2]["ok"]["output"]["tokens"]
            sequence, state, expected = list(prompt), params["seed"], []
            for _ in range(count):
                row, greedy = reference(sequence)
                row = list(struct.unpack(f"<{VOCAB}f", struct.pack(f"<{VOCAB}f", *row)))
                state, token = sample(row, state, params["temperature"], params.get("top_k", 0),
                                      params.get("top_p", 1.0))
                sampled_any |= token != greedy
                expected.append(token)
                sequence.append(token)
            assert got == expected, (params, got, expected)
        assert sampled_any, "sampling never left the greedy path"

        # A stop token is emitted and ends the request; the rest of max_tokens is not generated.
        stop = tokens[1]
        emitted = tokens.index(stop) + 1
        replies = run(exe, root, domain, model, {"tokens": prompt, "max_tokens": len(tokens), "stop_ids": [stop]},
                      ticks=emitted)
        assert replies[-2]["ok"]["output"]["tokens"] == tokens[:emitted], replies

        # Requests outside the vocabulary or wider than every bucket are refused at open.
        for bad in ({"tokens": [VOCAB], "max_tokens": 1}, {"tokens": [1] * 17, "max_tokens": 1},
                    {"tokens": [1], "temperature": -1}, {"tokens": [1], "temperature": 1, "top_p": 0},
                    {"tokens": [1], "temperature": 1, "top_k": -2}):
            refused = run(exe, root, domain, model, bad)[4]
            assert "error" in refused, refused

        # Same worker, optional CUDA extension, same prompt and decoded tokens.
        plugin = root / "workspace.so"
        subprocess.run(["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                        "-fvisibility=hidden", "-DTOY_CUDA_WORKSPACE", *include,
                        "-I", ROOT / "src/plugins/devices/cuda/native/include", "-I", cuda / "include",
                        ROOT / "tests/fixtures/step_program/toy_step.cpp", "-o", plugin,
                        "-L", lib, "-l:libcudart.so.13"], check=True)
        write_program(program, plugin, model, 8)
        checked = run(exe, root, domain, model, {"tokens": prompt, "max_tokens": max_tokens})
        assert checked[2]["ok"]["program"]["cuda_device_abi"] == 1, checked
        assert checked[2]["ok"]["program"]["cuda_device"] == device
        assert checked[2]["ok"]["program"]["cuda_workspace_abi"] == 1, checked
        assert checked[-2]["ok"]["output"]["tokens"] == tokens, checked

        manifest = program / "program.json"
        data = json.loads(manifest.read_text())
        # Reject before state allocation. The ordinary constructor would succeed.
        data["options"]["min_sms"] = device["sms"] + 1
        manifest.write_text(json.dumps(data))
        assert "incompatible CUDA device" in run(exe, root, domain, model)[2]["error"]
        del data["options"]["min_sms"]
        data["options"]["reject_binding"] = 1
        manifest.write_text(json.dumps(data))
        refused = run(exe, root, domain, model)[2]
        assert "CUDA workspace binding: insufficient test scratch" in refused["error"], refused
        assert (root / "model.bin.cleaned").is_file()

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
