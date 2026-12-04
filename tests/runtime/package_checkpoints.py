"""Exercise opt-in package snapshots through the GPU service and the direct Rust SDK."""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from tests.integration.service import ROOT, call, comparison_env


@contextmanager
def _running_service(folder, config, env, binary):
    path, sock = folder / "catalog.json", folder / "engine.sock"
    path.write_text(json.dumps(config))
    proc = subprocess.Popen(
        [binary, "serve", path, sock],
        cwd=folder,
        env=env if binary == ROOT / "target/release/muxrt" else comparison_env(env),
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 240
        while not sock.exists():
            if proc.poll() is not None:
                raise RuntimeError(f"service exited during catalog startup with status {proc.returncode}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"service did not publish {sock} within 240 seconds")
            time.sleep(0.01)
        yield sock, proc
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=20)
        sock.unlink(missing_ok=True)


@contextmanager
def serve(folder, config, env, *, binary=ROOT / "target/release/muxrt"):
    with _running_service(folder, config, env, binary) as (sock, _):
        yield sock


@contextmanager
def measured_service(folder, config, env, *, binary=ROOT / "target/release/muxrt"):
    with _running_service(folder, config, env, binary) as (sock, process):
        # A rebuild can replace the launch path while the original service still runs.
        digest = sha256(Path(f"/proc/{process.pid}/exe").read_bytes()).hexdigest()
        yield sock, digest


def job(ident):
    return {
        "id": ident,
        "model": "latent-denoiser",
        "task": "guided-latent",
        "trace": True,
        "input": {"noise": [0.5, -0.25]},
    }


def feed(sock, ident, seq, offset):
    return call(
        sock,
        {
            "append_input": ident,
            "chunk": {"sequence": seq, "end": seq == 1, "data": {"offset": offset}},
        },
    )


def to_second_boundary(sock, request):
    first = call(sock, request)
    assert first.get("partial") == {"completed_noise_steps": 1}, first
    next_row = feed(sock, request["id"], 0, [0.25, 0.5])
    assert (
        next_row.get("partial") == {"completed_noise_steps": 2}
        and next_row["next_sequence"] == 1
    ), next_row


def replay(python):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        source = ROOT / "examples/latent_denoiser"
        variant = folder / "variant"
        shutil.copytree(source, variant)
        weights = variant / "weights.bin"
        data = bytearray(weights.read_bytes())
        data[2] ^= 3
        weights.write_bytes(data)
        cat = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    ROOT / "tools/catalog.py",
                    source,
                    variant,
                    "--gpu-only",
                    "--python",
                    python,
                ]
            )
        )
        a, b = cat["plans"]
        (device,) = a["compute"]
        env = os.environ | {
            "MUXRT_CACHE": str(folder / "cache"),
            "MUXRT_POLICY": "interactive",
        }
        sdk_config = folder / "sdk.json"
        supported = dict(
            a,
            id="checked",
            input_equals={"/noise/0": 0.5, "/mode": "standard"},
            input_optional=["/mode"],
        )
        unsupported = dict(a, id="unmatched", input_equals={"/noise/0": 1})
        required = dict(a, id="required-mode", input_equals={"/mode": "standard"})
        sdk_config.write_text(
            json.dumps(dict(cat, plans=[a, b, supported, unsupported, required]))
        )
        normal_job = dict(job("standalone"), task="sample-latent")
        request = folder / "request.json"
        request.write_text(json.dumps(normal_job))
        sdk = json.loads(
            subprocess.check_output(
                [
                    ROOT / "target/release/examples/relocate",
                    sdk_config,
                    a["id"],
                    supported["id"],
                    request,
                    "--check-staging",
                ],
                env=env if binary == ROOT / "target/release/muxrt" else comparison_env(env),
                text=True,
                timeout=120,
            )
        )
        assert sdk["equal"] and sdk["transfer"]["snapshot"]["payload_bytes"] == 10
        assert sdk["transfer"]["serialized_bytes"] == sdk["transfer"]["snapshot"]["bytes"] > 10
        rejected_input = json.loads(
            subprocess.check_output(
                [
                    ROOT / "target/release/examples/relocate",
                    sdk_config,
                    a["id"],
                    unsupported["id"],
                    request,
                    "--check-input-refusal",
                ],
                env=env if binary == ROOT / "target/release/muxrt" else comparison_env(env),
                text=True,
                timeout=120,
            )
        )
        assert rejected_input["equal"] and "/noise/0" in rejected_input["input_refusal"]
        strict_missing = subprocess.check_output(
            [
                ROOT / "target/release/examples/relocate",
                sdk_config,
                a["id"],
                required["id"],
                request,
                "--check-input-refusal",
            ],
            env=env if binary == ROOT / "target/release/muxrt" else comparison_env(env),
            text=True,
            timeout=120,
        )
        assert "/mode" in json.loads(strict_missing)["input_refusal"]
        small = dict(
            cat, pressure_migration=True, devices=cat["devices"] | {device: 425}
        )
        with serve(folder, small, env) as sock:
            to_second_boundary(sock, dict(job("reference"), plan=a["id"]))
            reference = feed(sock, "reference", 1, [-0.125, 0.25])["ok"]
            for ident in ("keep", "drop"):
                to_second_boundary(sock, dict(job(ident), plan=a["id"]))
            foreground = call(
                sock, dict(normal_job, id="foreground", plan=b["id"], priority=10)
            )
            assert "ok" in foreground, foreground
            owners = call(sock, {"resources": True})["owners"]
            images = [r for r in owners if r["kind"] == "host_checkpoint"]
            assert {r["request"] for r in images} == {"keep", "drop"}
            assert not any(
                r["kind"] == "resident" and r["plan"] == a["id"] for r in owners
            )
            assert call(sock, {"cancel": "drop"})["cancel_requested"]
            assert all(
                r.get("request") != "drop"
                for r in call(sock, {"resources": True})["owners"]
            )
            bad = feed(sock, "keep", 1, [0.25])
            assert "error" in bad and bad["next_sequence"] == 1, bad
            resumed = feed(sock, "keep", 1, [-0.125, 0.25])
            assert resumed.get("ok") == reference, resumed
            parked, restored = [
                s for s in resumed["trace"] if s["phase"] in ("park", "restore")
            ]
            fg_start = foreground["trace"][0]["dispatch_us"]
            assert parked["finish_us"] <= fg_start < restored["dispatch_us"]
            assert (
                parked["resources"]["checkpoint_bytes"]
                == restored["resources"]["checkpoint_bytes"]
            )
            assert all(
                r["kind"] != "host_checkpoint"
                for r in call(sock, {"resources": True})["owners"]
            )
        # Run two revisions concurrently. Leave plan unpinned so the routing check can compare the loaded codec identities.
        with serve(folder, cat, env) as sock:
            call(sock, dict(normal_job, id="warm", plan=a["id"]))
            to_second_boundary(sock, job("moving"))
            (source_id,) = [
                r["plan"]
                for r in call(sock, {"resources": True})["owners"]
                if r.get("request") == "moving"
            ]
            assert source_id == a["id"]
            assert "ok" in call(sock, dict(normal_job, id="warm-other", plan=b["id"]))
            wrong = call(
                sock, {"relocate": "moving", "target": b["id"], "staging_mib": 1}
            )
            assert "incompatible snapshot protocol or group" in wrong.get(
                "error", ""
            ), wrong
            surviving = feed(sock, "moving", 1, [-0.125, 0.25])
            assert surviving["ok"] == reference and surviving["plan"] == a["id"]
        # Keep a session pinned to a second worker registration on the same physical GPU.
        # Retiring this target would discard live work. Consolidate the unpinned source instead.
        replica = dict(a, id=a["id"] + "-replica", plugin="replica-worker", step_ms=500)
        config = dict(
            cat,
            plugins=cat["plugins"] | {"replica-worker": cat["plugins"][a["plugin"]]},
            plans=[dict(a, step_ms=1), replica, dict(b, step_ms=900)],
            pressure_migration=True,
            devices=cat["devices"] | {device: 850},
        )
        with serve(folder, config, env) as sock:
            to_second_boundary(sock, job("mobile"))
            to_second_boundary(sock, dict(job("fixed"), plan=replica["id"]))
            before = call(sock, {"resources": True})["owners"]
            assert any(
                r.get("request") == "mobile" and r["plan"] == a["id"] for r in before
            )
            urgent = call(
                sock, dict(normal_job, id="urgent", plan=b["id"], priority=10)
            )
            assert "ok" in urgent, urgent
            after = call(sock, {"resources": True})["owners"]
            assert {
                r.get("request")
                for r in after
                if r["kind"] == "session" and r["plan"] == replica["id"]
            } == {"mobile", "fixed"}, after
            assert not any(r["plan"] == a["id"] for r in after)
            mobile = feed(sock, "mobile", 1, [-0.125, 0.25])
            fixed = feed(sock, "fixed", 1, [-0.125, 0.25])
            assert mobile["ok"] == fixed["ok"] == reference
            (move,) = [step for step in mobile["trace"] if step["phase"] == "relocate"]
            assert (
                move["resources"]["restored"]
                and move["resources"]["waiting_request"] == "urgent"
            )
            assert move["finish_us"] <= urgent["trace"][0]["dispatch_us"]
            assert all(t["phase"] != "relocate" for t in fixed["trace"])
        return {
            "device": device,
            "gpu_budget_mib": 425,
            "consolidation": {
                "gpu_budget_mib": 850,
                "reservation": move["resources"]["reserved_mib"],
                "move_ms": move["ms"],
                "fixed_and_moved_equal_reference": True,
                "distinct_worker_registrations": True,
            },
            "source_revision": a["options"]["revision"],
            "other_revision": b["options"]["revision"],
            "reference": reference,
            "sdk": sdk,
            "sdk_refused_input_preserved_source": rejected_input,
            "host_images": images,
            "serialized_bytes": parked["resources"]["checkpoint_bytes"],
            "park_finished_us": parked["finish_us"],
            "foreground_started_us": fg_start,
            "restore_started_us": restored["dispatch_us"],
            "cancelled_image_released": True,
            "retried_sequence": bad["next_sequence"],
            "restored_equals_reference": True,
            "revision_refusal": wrong["error"],
            "original_survived_refusal": True,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("python", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(replay(str(args.python.resolve())), indent=2) + "\n"
    )
