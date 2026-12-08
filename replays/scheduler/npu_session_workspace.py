"""Verify NPU graph output reuse and scheduling against a live CUDA session's host reservation."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from array import array
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path

from tests.harness.package_checkpoints import job, serve
from tests.harness.service import ROOT, call


def build(root, blob, python, *, chain=False, model_file="workspace_model.py"):
    package = root / "permute"
    package.mkdir()
    blob_name = "wide-int32.blob"
    shutil.copyfile(blob, package / blob_name)
    shutil.copyfile(
        ROOT / "tests/fixtures/npu_integer" / model_file, package / "model.py"
    )
    graph = {
        "blob": blob_name,
        "min_graph_version": "1.0",
        "pci_ids": ["0x8086:0xad1d"],
        "ports": {
            k: {"direction": direction, "dtype": "int32", "shape": [256, 1024]}
            for k, direction in [("x", "input"), ("y", "output")]
        },
    }
    target = {
        "resident_mib": {"cpu:0": 128},
        "session_mib": {"cpu:0": 2},
        "work_mib": {"cpu:0": 16},
        "phase_work_mib": {"receive": {"cpu:0": 1}},
        "provider_options": {"graphs": {"permute": graph}},
    }
    if chain:
        target["provider_options"]["graphs"]["consumer"] = graph
    spec = {
        "abi": 1,
        "tasks": ["permute"],
        "entrypoint": "model:load_model",
        "files": ["model.py", blob_name],
        "targets": {"intel-npu": target},
    }
    (package / "muxrt_model.json").write_text(json.dumps(spec))
    cfg = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                ROOT / "src/products/muxrt/tools/catalog.py",
                package,
                ROOT / "src/products/muxrt/examples/latent_denoiser",
                "--python",
                python,
            ]
        )
    )
    (npu,) = [p for p in cfg["plans"] if p["compute"][0].startswith("npu:")]
    (gpu,) = [p for p in cfg["plans"] if p["compute"][0].startswith("cuda:")]
    cfg["devices"]["cpu:0"] = 899
    cfg["pressure_migration"] = False
    return cfg, npu, gpu


def run(root, cfg, npu, gpu, mode, report, expected):
    root.mkdir()
    env = os.environ | {"MUXRT_CACHE": str(root.parent / "cache")}
    marker = root / "selected"
    busy = (
        Path("/sys/bus/pci/devices")
        / npu["compute"][0].split(":", 1)[1]
        / "npu_busy_time_us"
    )
    request = {
        "id": "npu",
        "task": "permute",
        "plan": npu["id"],
        "trace": True,
        "input": {"report": report, "marker": str(marker)},
    }
    chunk = {"sequence": 0, "end": True, "data": mode}
    with serve(root, cfg, env) as sock, ThreadPoolExecutor(1) as pool:
        assert call(sock, request)["partial"] == "mode"
        assert call(sock, dict(job("cuda"), plan=gpu["id"]))["partial"] == {
            "completed_noise_steps": 1
        }
        before = int(busy.read_text())
        result = pool.submit(
            call, sock, {"append_input": "npu", "chunk": chunk}, timeout=20
        )
        try:
            until = time.monotonic() + 8
            while not marker.exists():
                assert not result.done() and time.monotonic() < until
                time.sleep(0.005)
            try:
                result.result(timeout=2)
                early = True
            except TimeoutError:
                early = False
            status = call(sock, {"resources": True})
            owner = next(
                (r for r in status["owners"] if r.get("request") == "npu"), None
            )
            waiting = None if owner is None else owner.get("next_work_mib")
            host = status["domains"]["cpu:0"]
            assert host["grantable_mib"] == (3 if early else 1), host
        finally:
            finish = call(
                sock,
                {
                    "append_input": "cuda",
                    "chunk": {"sequence": 0, "end": True, "data": {"offset": [0, 0]}},
                },
            )
            assert finish["ok"]["device"].startswith("cuda")
        answer = result.result()
        assert early == (report and mode in ("reuse", "readonly", "borrow-chain")), (
            answer
        )
        assert waiting == ({"cpu:0": 2} if report and not early else None), waiting
        delta = int(busy.read_text()) - before
        assert delta > 0
        tick = answer["trace"][-1]
        reserved = tick["reserved_work_mib"]["cpu:0"]
        staging = answer["ok"]["staging_bytes"]
        assert staging == (1 << 20 if mode in ("fresh", "copy-chain") else 0)
        assert reserved == (16 if not report else 1 + (staging >> 20))
        assert staging <= tick["resources"]["python_peak"] < staging + (1 << 20)
        assert answer["ok"]["digest"] == expected and answer["ok"]["same_buffer"] == (
            mode != "fresh"
        )
        if mode in ("copy-chain", "borrow-chain"):
            copies = answer["ok"]["native_copy_bytes"]
            assert copies["producer"] == {"input": 1 << 20, "output": staging}, copies
            assert copies["consumer"] == {"input": 1 << 20, "output": 1 << 20}, copies
        assert (tick["finish_us"] < finish["trace"][-1]["finish_us"]) == early
    sdk = subprocess.check_output(
        [
            ROOT / "target/release/examples/stream_input",
            root / "catalog.json",
            npu["id"],
        ],
        input=json.dumps(request) + "\n" + json.dumps(chunk) + "\n",
        text=True,
        env=env,
    )
    assert json.loads(sdk.splitlines()[-1])["ok"] == answer["ok"]
    return {
        "mode": mode,
        "reports": report,
        "sdk_matches": True,
        "finished_before_cuda_release": early,
        "host_reserved_while_peer_held_mib": host["reserved_mib"],
        "selected_work_mib": reserved,
        "python_peak_bytes": tick["resources"]["python_peak"],
        "npu_busy_delta_us": delta,
        "output": answer["ok"],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("blob", type=Path)
    cli.add_argument("python", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--chain", action="store_true", help="compare two linked graph calls"
    )
    args = cli.parse_args()
    indices = [j * 256 + i for i in range(256) for j in range(1024)]
    expected_values = [indices[n] for n in indices] if args.chain else indices
    expected = hashlib.sha256(array("i", expected_values)).hexdigest()
    cases = (
        [("copy-chain", True), ("borrow-chain", True)]
        if args.chain
        else [("reuse", False), ("reuse", True), ("fresh", True), ("readonly", True)]
    )
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        cfg, npu, gpu = build(root, args.blob, args.python, chain=args.chain)
        rows = [
            run(root / f"{mode}-{report}", cfg, npu, gpu, mode, report, expected)
            for mode, report in cases
        ]
        args.output.write_text(
            json.dumps(
                {
                    "npu": npu["compute"],
                    "gpu": gpu["compute"],
                    "host_limit_mib": 899,
                    "reference": expected,
                    "trials": rows,
                },
                indent=2,
            )
            + "\n"
        )
