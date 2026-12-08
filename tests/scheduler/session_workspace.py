"""Exercise request-dependent activation sizes in a CUDA package under shared-device pressure."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path

from tests.runtime.package_checkpoints import serve
from tests.integration.service import ROOT, call

MODEL = """
import json
from pathlib import Path
import torch

class Session:
    def __init__(self, data):
        self.initial = data["value"]
        self.marker = data.get("prepared")
        self.mib = None
        self.prepared = False

    def append(self, chunk):
        self.mib = chunk["data"]

class Model:
    def __init__(self, context):
        self.domain = context["device"]
        self.gain, self.bias = json.loads((context["root"] / "weights.json").read_text())
        torch.cuda.init()

    def open(self, task, data):
        return Session(data)

    def step(self, state):
        if state.mib is None:
            return {"phase":"open", "next_phase":"receive",
                    "telemetry":{"next_work_mib":{self.domain:0}}, "input_boundary":{"update":"size"}}
        if not state.mib:
            return {"phase":"release", "output":"released"}
        if not state.prepared:
            state.prepared = True
            if state.marker:
                Path(state.marker).touch()
            return {"phase":"prepare", "next_phase":"apply",
                    "telemetry":{"next_work_mib":{self.domain:state.mib}}}
        before = torch.cuda.memory_allocated()
        x = torch.full((state.mib * 262144,), state.initial, device="cuda", dtype=torch.float32)
        x.mul_(self.gain).add_(self.bias)
        return {"phase":"apply", "telemetry":{"activation_bytes":torch.cuda.memory_allocated() - before},
                "output":{"value":x[-1].item(), "samples":x.numel()}}

load_model = Model
"""


def catalog(folder, python):
    package = folder / "package"
    package.mkdir()
    spec = {
        "abi": 1,
        "model": "variable",
        "tasks": ["apply"],
        "files": ["weights.json"],
        "targets": {
            "cuda": {
                "resident_mib": {"$device": 384},
                "session_mib": {},
                "work_mib": {"$device": 32},
                "phase_work_mib": {"receive": {"$device": 1}},
            }
        },
    }
    (package / "muxrt_model.py").write_text("MUXRT_MODEL = " + repr(spec) + "\n" + MODEL)
    (package / "weights.json").write_text("[3, 1]")
    raw = subprocess.check_output(
        [
            sys.executable,
            ROOT / "products/muxrt/tools/catalog.py",
            package,
            "--gpu-only",
            "--python",
            python,
        ]
    )
    cfg = json.loads(raw)
    (plan,) = cfg["plans"]
    (gpu,) = plan["compute"]
    peer = dict(plan, id="peer", model="peer", work_mib={gpu: 1})
    cfg.update(
        plans=[dict(plan, id="variable"), peer], devices=cfg["devices"] | {gpu: 776}
    )
    return cfg, gpu


def replay(root, cfg, gpu, binary, size, expect_early):
    root.mkdir()
    marker = root / "prepared"

    def job(ident):
        return {
            "id": ident,
            "plan": ident,
            "task": "apply",
            "trace": True,
            "input": {"value": 2.0, "prepared": str(marker)},
        }

    def chunk(mib):
        return {"sequence": 0, "end": True, "data": mib}

    env = dict(os.environ, MUXRT_CACHE=str(root / "cache"))
    with serve(root, cfg, env, binary=binary) as sock, ThreadPoolExecutor(1) as pool:
        for ident in ("variable", "peer"):
            assert call(sock, job(ident))["partial"] == "size"
        future = pool.submit(
            call, sock, {"append_input": "variable", "chunk": chunk(size)}, timeout=20
        )
        try:
            until = time.monotonic() + 5
            while not marker.exists():
                assert not future.done() and time.monotonic() < until
                time.sleep(0.005)
            try:
                future.result(timeout=2)
                early = True
            except TimeoutError:
                early = False
            inspection = call(sock, {"resources": True})
            owners = inspection["owners"]
            assert not any(r["kind"] == "workspace" for r in owners)
            holder = next((r for r in owners if r.get("request") == "variable"), None)
            assert (holder is None) == early, holder
            pending = (
                None if holder is None else holder.get("next_work_mib", {}).get(gpu)
            )
            assert inspection["domains"][gpu]["reserved_mib"] == 768
            assert inspection["domains"][gpu]["grantable_mib"] == 8
        finally:
            release = call(sock, {"append_input": "peer", "chunk": chunk(0)})
            assert release["ok"] == "released", release
        answer = future.result()
        assert early == expect_early, (early, answer)
        trace = answer["trace"]
        prepare = next(r for r in trace if r["phase"] == "prepare")
        apply = next(r for r in trace if r["phase"] == "apply")
        assert prepare["reserved_work_mib"][gpu] == 1
        assert apply["resources"]["activation_bytes"] == size << 20
        assert (apply["finish_us"] < release["trace"][-1]["finish_us"]) == early
        assert answer["ok"] == {"samples": size * 262144, "value": 7.0}
    direct = subprocess.check_output(
        [
            ROOT / "target/release/examples/stream_input",
            root / "catalog.json",
            "variable",
        ],
        input=json.dumps(job("variable")) + "\n" + json.dumps(chunk(size)) + "\n",
        text=True,
        env=env,
    )
    assert json.loads(direct.splitlines()[-1])["ok"] == answer["ok"]
    return {
        "activation_mib": size,
        "reserved_mib": apply["reserved_work_mib"][gpu],
        "finished_with_peer_resident": early,
        "waiting_next_work_mib": pending,
        "sdk_matches": True,
        "output": answer["ok"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("python", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg, gpu = catalog(root, args.python.resolve())
        result = {
            "compute": gpu,
            "device_budget_mib": 776,
            "concurrent_workspace_mib": 8,
        }
        for label, binary in [
            ("baseline", args.baseline),
            ("current", ROOT / "target/release/muxrt"),
        ]:
            if binary:
                rows = []
                for size in (2, 9):
                    row = replay(
                        root / f"{label}-{size}",
                        cfg,
                        gpu,
                        binary.resolve(),
                        size,
                        label == "current" and size <= 8,
                    )
                    assert row["reserved_mib"] == (
                        size if label == "current" else 32
                    ), row
                    assert row["waiting_next_work_mib"] == (
                        size if label == "current" and size > 8 else None
                    )
                    rows.append(row)
                result[label] = rows
        args.output.write_text(json.dumps(result, indent=2) + "\n")
