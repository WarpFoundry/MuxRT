"""Deploy unknown package revisions without an architecture descriptor or catalog edits."""

import argparse
import json
import math
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from tests.harness.package_checkpoints import serve
from tests.harness.service import ROOT, call


def reference(rows, latent):
    for a, b in zip([0.25, 0.49, 0.81], [0.49, 0.81, 1.0]):
        hidden = [
            math.tanh(
                row[0] * latent[0] + row[1] * latent[1] + row[2] * (1 - a) + row[3]
            )
            for row in rows
        ]
        noise = [sum(h * row[j] for row, h in zip(rows, hidden)) for j in (4, 5)]
        latent = [
            math.sqrt(b / a) * (x - math.sqrt(1 - a) * e) + math.sqrt(1 - b) * e
            for x, e in zip(latent, noise)
        ]
    return latent


def trial(python):
    template = ROOT / "src/products/muxrt/examples/latent_denoiser"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        packed = root / "packed"
        dense = root / "dense"
        simple = root / "one-call"
        shutil.copytree(template, packed)
        shutil.copytree(template, dense)
        simple.mkdir()
        # Independent source rows. The two-channel packed checkpoint retains rows 0 and 2.
        compressed = [
            [v / 8 for v in row] for row in [(2, -1, 1, 0, 3, -3), (-2, 3, 0, 1, 1, 2)]
        ]
        rows = [
            [0.27, -0.12, 0.13, 0, 0.37, -0.38],
            [0.25, 0.5, 0.125, 0.25, -0.25, 0.625],
            [-0.24, 0.36, 0.01, 0.12, 0.12, 0.26],
            [-0.5, -0.375, 0.375, 0.25, 0.125, 0.5],
        ]
        (dense / "weights.bin").write_bytes(
            bytes([0, len(rows)])
            + struct.pack("<24f", *(v for row in rows for v in row))
        )
        (simple / "coefficients").write_text("7")
        (
            simple / "muxrt_model.py"
        ).write_text("""MUXRT_MODEL = {"abi":1,"tasks":["score"],"files":["coefficients"],
"targets":{"linux-host":{"resident_mib":{"cpu:0":32},"work_mib":{"cpu:0":1},"session_mib":{},"batch":{"score":4}}}}
import os
print("model import diagnostic", flush=True)
def load_model(context):
    n = int((context["root"] / "coefficients").read_text())
    buffer = bytearray()
    def predict(task, x):
        buffer.append(1)
        os.write(1, b"model native diagnostic" + bytes([10]))
        return {"score": n * x["x"]}
    def predict_batch(task, inputs):
        return [{"ok": {"score": n*x["x"], "width": len(inputs)}} if "x" in x
                else {"error":"missing x in batch"} for x in inputs]
    predict.predict_batch = predict_batch
    predict.resident_pool_bytes = lambda: {"cpu:0": {"quota": 1048576, "allocated": len(buffer)}}
    return predict
""")

        def catalog(*folders):
            raw = subprocess.check_output(
                [
                    sys.executable,
                    ROOT / "src/products/muxrt/tools/catalog.py",
                    *folders,
                    "--legacy-elastic",  # this reference catalog also contains a CPU-only model
                    "--python",
                    python,
                ]
            )
            return json.loads(raw)

        manifest = catalog(dense, packed, simple)
        plans = {
            Path(p["release"]["muxrt_model.py"]["source"]).parent.name: p
            for p in manifest["plans"]
        }
        original = plans["packed"]
        moved = root / "copy"
        shutil.copytree(packed, moved)
        same = catalog(moved)["plans"][0]["id"]
        assert same == original["id"]
        with (moved / "muxrt_model.py").open("a") as f:
            f.write("\n# new source revision\n")
        assert catalog(moved)["plans"][0]["id"] != same
        assert original["id"] != plans["dense"]["id"]
        (device,) = original["compute"]
        assert device.startswith("cuda:") and plans["dense"]["compute"] == [device]
        path = root / "catalog.json"
        path.write_text(json.dumps(manifest))
        env = dict(os.environ, MUXRT_CACHE=str(root / "cache"))

        def run_sdk(plan, job, extra=None):
            return subprocess.run(
                [ROOT / "target/release/examples/stream_input", path, plan["id"]],
                input=json.dumps(job) + "\n",
                text=True,
                capture_output=True,
                env=env | (extra or {}),
                check=False,
                timeout=120,
            )

        job = {
            "id": "sample",
            "model": "latent-denoiser",
            "task": "sample-latent",
            "trace": True,
            "input": {"noise": [0.5, -0.25]},
        }
        # Simulate a runtime distribution with no built-in architecture descriptors or models.
        install = root / "minimal-engine"
        (install / "src/products/muxrt/tools").mkdir(parents=True)
        for name in ("catalog.py", "composition.py", "deployment.py"):
            shutil.copy2(ROOT / "src/products/muxrt/tools" / name, install / "src/products/muxrt/tools")
        runtime = install / "src/platform/python/runtime"
        runtime.mkdir(parents=True)
        for name in [
            "__init__.py",
            "activation.py",
            "checkpoint_contract.py",
            "cooperation.py",
            "device_plugins.py",
            "forward.py",
            "model_package.py",
            "extension.py",
            "package_worker.py",
            "plugin_contract.py",
            "release_modules.py",
            "python_identity.py",
            "session_checkpoint.py",
            "task_worker.py",
            "worker_frames.py",
            "worker_memory.py",
            "worker_sessions.py",
        ]:
            shutil.copy2(ROOT / "src/platform/python/runtime" / name, runtime)
        shutil.copytree(ROOT / "src/platform/python/runtime/planning", runtime / "planning",
                        ignore=shutil.ignore_patterns("__pycache__"))
        providers = ["cuda", "host"]
        for provider in providers:
            shutil.copytree(
                ROOT / "src/plugins/devices" / provider,
                install / "src/plugins/devices" / provider,
            )
        # The distribution declares exactly the plugins it ships.
        composition = install / "src/products/muxrt/composition.json"
        composition.parent.mkdir(parents=True)
        composition.write_text(json.dumps({"abi": 1, "plugins": [f"devices.{provider}" for provider in providers]}))
        binary = install / "muxrt"
        shutil.copy2(ROOT / "target/release/muxrt", binary)
        minimal_catalog = install / "catalog.json"
        minimal_catalog.write_bytes(
            subprocess.check_output(
                [
                    sys.executable,
                    install / "src/products/muxrt/tools/catalog.py",
                    packed,
                    "--python",
                    python,
                ]
            )
        )
        with minimal_catalog.open() as f:
            minimal_config = json.load(f)
            (minimal_plan,) = minimal_config["plans"]
        assert minimal_plan["id"] == original["id"]
        minimal_result = json.loads(
            subprocess.check_output(
                [binary, "run", minimal_catalog],
                input=json.dumps(job) + "\n",
                text=True,
                cwd=install,
                env=env,
                timeout=120,
            )
        )
        sdk_binary = install / "stream_input"
        shutil.copy2(ROOT / "target/release/examples/stream_input", sdk_binary)
        minimal_sdk = json.loads(
            subprocess.check_output(
                [sdk_binary, minimal_catalog, minimal_plan["id"]],
                input=json.dumps(job) + "\n",
                text=True,
                cwd=install,
                env=env | {"MUXRT_CACHE": str(root / "minimal-sdk-cache")},
                timeout=120,
            )
        )
        with serve(
            install,
            minimal_config,
            env | {"MUXRT_CACHE": str(root / "minimal-service-cache")},
            binary=binary,
        ) as minimal_sock:
            minimal_service = call(minimal_sock, job)
        assert minimal_sdk["ok"] == minimal_service["ok"] == minimal_result["ok"]
        sock = root / "muxrt.sock"
        proc = subprocess.Popen(
            [ROOT / "target/release/muxrt", "serve", path, sock],
            env=env,
            start_new_session=True,
        )
        try:
            for _ in range(500):
                if sock.exists():
                    break
                assert proc.poll() is None
                time.sleep(0.01)
            results = {}
            for label, coefficients in [("dense", rows), ("packed", compressed)]:
                plan = plans[label]
                request = dict(job, id=label, plan=plan["id"], devices=[device])
                reply = call(sock, request)
                assert "ok" in reply, reply
                sdk = run_sdk(plan, request)
                sdk.check_returncode()
                got = json.loads(sdk.stdout)["ok"]
                assert (
                    got == reply["ok"]
                    and got["device"] == "cuda:0"
                    and got["hidden_channels"] == len(coefficients)
                )
                expected = reference(coefficients, job["input"]["noise"])
                error = max(
                    abs(a - b) for a, b in zip(expected, got["latent"], strict=True)
                )
                assert error < 1e-6 and len(reply["trace"]) == 3
                assert all(
                    t["work"] == {"unit": "noise_steps", "count": 1}
                    and t["tokens"] == 0
                    for t in reply["trace"]
                )
                results[label] = {
                    "revision": plan["options"]["revision"],
                    "expected": expected,
                    "output": got,
                    "max_abs": error,
                    "denoise_steps": len(reply["trace"]),
                    "sdk_equals_service": True,
                }
            assert call(sock, {"id": "plain", "task": "score", "input": {"x": 6}})[
                "ok"
            ] == {"score": 42}

            owners = call(sock, {"resources": True})["owners"]
            score_owner = next(
                r
                for r in owners
                if r["kind"] == "resident" and r["plan"] == plans["one-call"]["id"]
            )
            score_pool = score_owner["resident_pool_bytes"]["cpu:0"]
            assert (score_pool["allocated"], score_pool["quota"]) == (1, 1048576)

            def run_jobs(catalog_path, jobs):
                stream = "".join(json.dumps(j) + "\n" for j in jobs)
                output = subprocess.check_output(
                    [ROOT / "target/release/muxrt", "run", catalog_path],
                    input=stream,
                    text=True,
                    env=env | {"MUXRT_POLICY": "round-robin"},
                    timeout=120,
                )
                return {r["id"]: r for r in map(json.loads, output.splitlines())}

            jobs = [
                dict(
                    job, id=f"session-{i}", plan=original["id"], input={"noise": noise}
                )
                for i, noise in enumerate(
                    [[0.5, -0.25], [-1, 0.75], [0.3, 1.1], [0.8, -1.25]]
                )
            ]
            batches = []
            for limit in (1, 2, 4):
                capacity = (
                    original["resident_mib"][device]
                    + len(jobs) * original["session_mib"][device]
                    + original["batch_work_mib"][limit - 1][device]
                )
                limited = dict(
                    manifest, devices=manifest["devices"] | {device: capacity}
                )
                limited_path = root / f"width-{limit}.json"
                limited_path.write_text(json.dumps(limited))
                replies = run_jobs(limited_path, jobs)
                dispatches = {}
                single_work = set()
                max_error = 0.0
                for j in jobs:
                    row = replies[j["id"]]
                    expected = reference(compressed, j["input"]["noise"])
                    error = max(
                        abs(a - b)
                        for a, b in zip(expected, row["ok"]["latent"], strict=True)
                    )
                    max_error = max(max_error, error)
                    assert [t["resources"]["noise_step"] for t in row["trace"]] == [
                        0,
                        1,
                        2,
                    ]
                    for t in row["trace"]:
                        width = t["resources"]["batch_requests"]
                        expected_work = original["batch_work_mib"][width - 1]
                        if width == 1:
                            if t["resources"]["noise_step"] > 0:
                                expected_work = original["phase_work_mib"]["denoise"]
                            single_work.add(t["reserved_work_mib"][device])
                        assert (
                            width == t["batch_width"]
                            and t["reserved_work_mib"] == expected_work
                        )
                        dispatches.setdefault(t["turn"], []).append(
                            (width, t["resources"]["noise_step"])
                        )
                assert max_error < 1e-6
                widths = []
                for _, members in sorted(dispatches.items()):
                    width, step = members[0]
                    assert len(members) == width and all(
                        m == (width, step) for m in members
                    )
                    widths.append(width)
                assert max(widths) == limit, (limit, widths)
                batches.append(
                    {
                        "domain_budget_mib": capacity,
                        "dispatch_widths": widths,
                        "single_workspace_mib": sorted(single_work),
                        "max_abs": max_error,
                    }
                )
            scores = [
                {
                    "id": f"score-{i}",
                    "task": "score",
                    "trace": True,
                    "input": {} if i == 5 else {"x": i},
                }
                for i in range(12)
            ]
            scored = run_jobs(path, scores)
            assert scored["score-5"]["error"] == "missing x in batch"
            for i in range(12):
                if i != 5:
                    assert scored[f"score-{i}"]["ok"]["score"] == 7 * i
            max_width = max(r.get("ok", {}).get("width", 1) for r in scored.values())
            assert max_width == 4
            assert minimal_result["ok"] == results["packed"]["output"]
            (packed / "weights.bin").write_bytes(b"mismatched")
            bad = run_sdk(original, job, {"MUXRT_CACHE": str(root / "cold-cache")})
            assert bad.returncode != 0 and "artifact digest mismatch" in bad.stderr, (
                bad.stderr
            )
            shutil.rmtree(packed)
            offline = run_sdk(original, job)
            offline.check_returncode()
            assert json.loads(offline.stdout)["ok"] == results["packed"]["output"]
            return {
                "device": device,
                "noise": job["input"]["noise"],
                "runs": results,
                "standalone_install_without_builtin_models": True,
                "standalone_entrypoints_verified": ["cli", "sdk", "service"],
                "single_forward_score": 42,
                "denoise_batches": batches,
                "terminal_max_width": max_width,
                "terminal_valid_peers": 11,
                "same_content_same_id": True,
                "code_only_change_new_id": True,
                "stale_weight_rejected": True,
                "installed_package_works_without_source": True,
            }
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=20)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("python", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(trial(str(args.python.resolve())), indent=2) + "\n"
    )
