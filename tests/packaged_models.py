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

from service import ROOT, call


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
    template = ROOT / "examples/latent_denoiser"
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
            simple / "edge_model.py"
        ).write_text("""EDGE_MODEL = {"abi":1,"tasks":["score"],"files":["coefficients"],
"targets":{"linux-host":{"resident_mib":{"cpu:0":32},"work_mib":{"cpu:0":1},"session_mib":{}}}}
import os
print("model import diagnostic", flush=True)
def load_model(context):
    n = int((context["root"] / "coefficients").read_text())
    def predict(task, x):
        os.write(1, b"model native diagnostic" + bytes([10]))
        return {"score": n * x["x"]}
    return predict
""")

        def catalog(*folders):
            raw = subprocess.check_output(
                [
                    sys.executable,
                    ROOT / "tools/catalog.py",
                    *folders,
                    "--python",
                    python,
                ]
            )
            return json.loads(raw)

        manifest = catalog(dense, packed, simple)
        plans = {
            Path(p["release"]["edge_model.py"]["source"]).parent.name: p
            for p in manifest["plans"]
        }
        original = plans["packed"]
        moved = root / "copy"
        shutil.copytree(packed, moved)
        same = catalog(moved)["plans"][0]["id"]
        assert same == original["id"]
        with (moved / "edge_model.py").open("a") as f:
            f.write("\n# new source revision\n")
        assert catalog(moved)["plans"][0]["id"] != same
        assert original["id"] != plans["dense"]["id"]
        (device,) = original["compute"]
        assert device.startswith("cuda:") and plans["dense"]["compute"] == [device]
        path = root / "catalog.json"
        path.write_text(json.dumps(manifest))
        env = dict(os.environ, EDGE_CACHE=str(root / "cache"))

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
        sock = root / "edge.sock"
        proc = subprocess.Popen(
            [ROOT / "target/release/edge", "serve", path, sock],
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
            paired = [
                dict(
                    job, id=f"session-{i}", plan=original["id"], input={"noise": noise}
                )
                for i, noise in enumerate([[0.5, -0.25], [-1, 0.75]])
            ]
            output = subprocess.check_output(
                [ROOT / "target/release/edge", "run", path],
                input="".join(json.dumps(j) + "\n" for j in paired),
                text=True,
                env=env | {"EDGE_POLICY": "round-robin"},
                timeout=120,
            )
            replies = {r["id"]: r for r in map(json.loads, output.splitlines())}
            turns = []
            for j in paired:
                result = replies[j["id"]]
                expected = reference(compressed, j["input"]["noise"])
                assert (
                    max(
                        abs(a - b)
                        for a, b in zip(expected, result["ok"]["latent"], strict=True)
                    )
                    < 1e-6
                )
                turns.append([t["turn"] for t in result["trace"]])
            assert max(t[0] for t in turns) < min(t[-1] for t in turns)
            (packed / "weights.bin").write_bytes(b"mismatched")
            bad = run_sdk(original, job, {"EDGE_CACHE": str(root / "cold-cache")})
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
                "single_forward_score": 42,
                "interleaved_session_turns": turns,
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
