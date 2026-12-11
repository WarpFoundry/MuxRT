"""Compile the minimal step-program worker and check that it runs inside its fixed memory grant.

The CPU reference arena runs everywhere; --cuda builds the same source against the private
CUDA pool and runs it on the first visible NVIDIA GPU.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

from tests.harness.service import ROOT

WIDTH = 64
STATE_DIGEST = "sha256:" + hashlib.sha256(b"step-program-fixture").hexdigest()


def write_program(directory, program_format):
    directory.mkdir()
    weights = [((r * 7 + c * 3) % 11 - 5) / 8 for r in range(WIDTH) for c in range(WIDTH)]
    (directory / "weights.bin").write_bytes(struct.pack(f"<I{len(weights)}f", WIDTH, *weights))
    (directory / "program.json").write_text(json.dumps({
        "abi": 1, "format": program_format, "builder": "fixture", "builder_version": "1",
        "fingerprint": "sha256:" + "0" * 64, "source_digest": "sha256:" + "1" * 64,
        "state_spec_digest": STATE_DIGEST, "buckets": [4, 1], "files": ["weights.bin"],
    }))
    return weights


def session(exe, messages):
    done = subprocess.run([exe], input="".join(json.dumps(m) + "\n" for m in messages),
                          text=True, capture_output=True, timeout=120)
    replies = [json.loads(line) for line in done.stdout.splitlines()]
    assert done.returncode == 0, done.stderr
    return replies


def trial(exe, root, domain, peak_mib, outside_mib, program_format, releases):
    weights = write_program(root / "program", program_format)
    plan = {"options": {"entry": str(root / "worker"), "program": "program"}}
    x = [(i % 5) - 2.0 for i in range(WIDTH)]
    expected = [sum(weights[r * WIDTH + c] * x[c] for c in range(WIDTH)) for r in range(WIDTH)]

    hello, prepared, loaded, ready, opened, ticked, _ = session(exe, [
        {"op": "hello"},
        {"op": "prepare_fixed_pool", "domain": domain, "peak_mib": peak_mib, "outside_pool_mib": outside_mib},
        {"op": "load", "plan": plan},
        {"op": "fixed_ready", "peak_mib": {domain: peak_mib}},
        {"op": "open", "request": {"id": "r", "task": "project", "input": {"x": x}}},
        {"op": "tick", "id": "r"},
        {"op": "unload"},
    ])
    assert hello["ok"]["abi"] == 1 and "ok" in prepared, (hello, prepared)
    receipt = loaded["ok"]["program"]
    grant, high = receipt["memory"]["grant_bytes"], receipt["memory"]["high_water_bytes"]
    assert sorted(receipt["buckets"]) == [1, 4] and receipt["state_spec_digest"] == STATE_DIGEST, receipt
    assert 0 < grant <= peak_mib << 20 and WIDTH * WIDTH * 4 <= high <= grant, receipt
    # The released staging block is reusable only where the memory can reuse blocks.
    used = receipt["memory"]["used_bytes"]
    assert (used < high) if releases else (used == high), receipt
    assert "ok" in ready, ready
    assert ready["ok"]["backed_bytes"] > 0 and ready["ok"]["high_water_bytes"] <= grant, ready
    output = ticked["ok"]["output"]
    assert max(abs(a - b) for a, b in zip(output, expected)) < 1e-3, (output[:4], expected[:4])

    # Buffers that outgrow the grant must fail at load, not later.
    greedy = {"options": {**plan["options"], "workspace_mib": (grant >> 20) + 1}}
    _, _, refused, _ = session(exe, [
        {"op": "hello"},
        {"op": "prepare_fixed_pool", "domain": domain, "peak_mib": peak_mib, "outside_pool_mib": outside_mib},
        {"op": "load", "plan": greedy},
        {"op": "unload"},
    ])
    assert "beyond the fixed grant" in refused["error"], refused
    return grant, high


def cuda_domain():
    uuid = subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader", "-i", "0"],
                          check=True, capture_output=True, text=True).stdout.strip()
    return "cuda:" + uuid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-include", default=os.environ.get("MUXRT_JSON_INCLUDE", "/usr/include"),
                        help="directory holding nlohmann/json.hpp (default: $MUXRT_JSON_INCLUDE or /usr/include)")
    parser.add_argument("--cuda", help="CUDA toolkit root holding include/ and lib/")
    args = parser.parse_args()
    command = ["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
               "-I", ROOT / "src/platform/native/include", "-I", args.json_include]
    if args.cuda:
        cuda = Path(args.cuda)
        command += ["-DMUXRT_CUDA", "-I", ROOT / "src/plugins/devices/cuda/native/include",
                    "-I", cuda / "include", f"-Wl,-rpath,{cuda / 'lib'}", "-L", cuda / "lib"]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        command += [ROOT / "tests/fixtures/step_program/worker.cpp", "-o", root / "worker"]
        if args.cuda:
            command += ["-l:libcublas.so.13", "-l:libcudart.so.13"]
        subprocess.run(command, check=True)
        if args.cuda:
            grant, high = trial(root / "worker", root, cuda_domain(), 1024, 128, "muxrt.step.cuda-blas", True)
        else:
            grant, high = trial(root / "worker", root, "cpu:0", 8, 0, "muxrt.step.reference", False)
    print(f"native step program: ok (high water {high} of {grant} bytes)")


if __name__ == "__main__":
    main()
