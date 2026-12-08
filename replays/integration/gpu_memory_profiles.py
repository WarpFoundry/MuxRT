"""Profile two CUDA models, admit an explicit child and reject overcommitted SDK/service launches."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from replays.runtime.compute_health import wait_for
from tests.harness.package_checkpoints import serve
from tests.harness.service import ROOT, call

MUXRT = ROOT / "target/release/muxrt"
SDK = ROOT / "target/release/examples/stream_input"


def free(uuid):
    return int(
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                uuid.split(":", 1)[1],
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
    )


def trial(directory, config):
    env = os.environ | {"MUXRT_CACHE": str(directory / "cache")}
    plans = {p["model"]: p for p in config["plans"]}
    bge, ddim = plans["bge-small-zh-v1.5"], plans["latent-denoiser"]
    d = bge["compute"][0]

    # Cold directory, shared GPU, serial inputs. Each calibration uses a separate real worker.
    def query(sock, p):
        case = p["memory_profile"]["cases"][0]
        result = call(
            sock,
            {
                "id": "real",
                "model": p["model"],
                "task": case["task"],
                "input": case["inputs"][0],
            },
            timeout=40,
        )
        assert "ok" in result, result
        return result["ok"]

    def start(sock, p, check=True):
        return subprocess.run(
            [MUXRT, "start", sock, p["id"]],
            capture_output=True,
            text=True,
            timeout=45,
            check=check,
            env=env,
        )

    def state(sock, p):
        return call(sock, {"instances": True})["instances"][p["id"]]

    with serve(directory, config, env) as sock:
        assert all(state(sock, p)["state"] == "unloaded" for p in (bge, ddim))
        before = free(d)
        bge_output = query(sock, bge)
        after_one = free(d)
        start(sock, ddim)
        ddim_output = query(sock, ddim)
        measured = {}
        for p in (bge, ddim):
            st = state(sock, p)
            report = st["lifecycle"]["memory_profile"]
            assert report["source"] == "measured"
            assert (
                report["resident_mib"] >= report["load"]["driver_mib"] > 0
                and report["load_peak_mib"] >= report["load"]["driver_mib"]
                and report["cases"][0]["sample"]["peak_tensor_bytes"] > 0
            )
            n = (report["resident_with_pool_mib"] * 115 + 99) // 100
            assert st["resident_mib"][d] == n
            owners = call(sock, {"resources": True})["owners"]
            assert any(
                o["kind"] == "resident"
                and o["plan"] == p["id"]
                and o["reserved_mib"][d] == n
                for o in owners
            )
            measured[p["model"]] = {
                "report": report,
                "grant_mib": n,
                "bootstrap_mib": p["resident_mib"][d],
            }
        assert (
            measured[bge["model"]]["grant_mib"] != measured[ddim["model"]]["grant_mib"]
        )
    cached = list((directory / "cache/memory-profiles").glob("*.json"))
    assert len(cached) == 2
    stamps = {p: p.stat().st_mtime_ns for p in cached}
    # The same deployment is restarted with a deliberately small usable fraction of physical VRAM.
    # Both fit individually, but once DDIM is resident the fresh read must refuse the second launch.
    statefile = directory / "catalog.json"
    single_peak = {
        p["model"]: measured[p["model"]]["grant_mib"]
        + max(
            (p.get("load_work_mib") or (p.get("batch_work_mib") or [p["work_mib"]])[0])[
                d
            ],
            (measured[p["model"]]["report"]["load_peak_mib"] * 115 + 99) // 100
            - measured[p["model"]]["grant_mib"],
        )
        for p in (bge, ddim)
    }
    idle_free = wait_for(lambda: free(d), lambda n: n >= before - 16)
    reserve = max(0, idle_free - max(single_peak.values()) - 32)
    config = dict(config, gpu_reserve_mib=reserve)
    with serve(directory, config, env) as sock:
        assert all(
            state(sock, p)["lifecycle"]["memory_profile"]["source"] == "cache"
            for p in (ddim, bge)
        )
        empty_free = free(d)
        # SDK starts this exact release once while the service has no resident model.
        case = bge["memory_profile"]["cases"][0]
        req = (
            json.dumps(
                {"id": "direct", "task": case["task"], "input": case["inputs"][0]}
            )
            + "\n"
        )

        def direct():
            return subprocess.run(
                [SDK, statefile, bge["id"]],
                input=req,
                check=False,
                capture_output=True,
                text=True,
                env=env,
                timeout=30,
            )

        available = direct()
        assert (
            available.returncode == 0
            and json.loads(available.stdout)["ok"] == bge_output
        ), available.stderr
        # Both SDKs load before reading stdin. The winner stays resident until it receives a job.
        wait_for(lambda: free(d), lambda n: n >= empty_free - 16)
        contenders = []
        try:
            for _ in range(2):
                contenders.append(
                    subprocess.Popen(
                        [SDK, statefile, bge["id"]],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        env=env,
                    )
                )
            wait_for(
                lambda: [p.poll() for p in contenders],
                lambda codes: any(v is not None for v in codes),
                timeout=45,  # Two independent cold launches can serialize driver initialization.
            )
            (rejected,) = [p for p in contenders if p.poll() is not None]
            assert (
                rejected.returncode and "GPU admission denied" in rejected.stderr.read()
            )
            (winner,) = [p for p in contenders if p is not rejected]
            out, err = winner.communicate(req, timeout=30)
            assert winner.returncode == 0 and json.loads(out)["ok"] == bge_output, err
        finally:
            for process in contenders:
                if process.poll() is None:
                    process.stdin.close()
                    process.wait(timeout=30)
        wait_for(lambda: free(d), lambda n: n >= empty_free - 16)
        start(sock, ddim)
        assert query(sock, ddim) == ddim_output
        held_free = free(d)
        denied = direct()
        assert denied.returncode and "GPU admission denied" in denied.stderr, (
            empty_free,
            held_free,
            reserve,
            single_peak,
            measured,
            denied.stderr,
        )
        declined = start(sock, bge, False)
        assert declined.returncode and (
            "GPU admission denied" in declined.stderr
            or "skipped_capacity" in declined.stderr
        ), declined
        assert query(sock, ddim) == ddim_output
        assert all(p.stat().st_mtime_ns == t for p, t in stamps.items())
    return {
        "device": d,
        "first_free_mib": before,
        "after_first_mib": after_one,
        "models": measured,
        "cache_reused": True,
        "constrained": {
            "empty_free_mib": empty_free,
            "after_ddim_free_mib": held_free,
            "reserve_mib": reserve,
            "independent_sdk_refusal": denied.stderr.strip(),
            "service_refused": True,
            "simultaneous_sdk_starts_admitted": 1,
            "healthy_ddim_unchanged": True,
        },
    }


def transient_trial(folder, base_catalog):
    """A batch releases a real CUDA allocation before its reply, leaving only the allocator peak."""
    package = folder / "spike"
    package.mkdir()
    cases = [{"task": "predict", "inputs": [2, 3]}]
    target = {
        "requires": ["cuda"],
        "resident_mib": {"$device": 384, "cpu:0": 768},
        "session_mib": {"$device": 1},
        "work_mib": {"$device": 48},
        "batch": {"predict": 2},
        "memory_profile": {"cases": cases, "margin_percent": 30},
    }
    spec = {
        "abi": 1,
        "model": "transient",
        "tasks": ["predict"],
        "files": [],
        "targets": {"cuda": target},
    }
    (package / "muxrt_model.py").write_text(
        "MUXRT_MODEL = "
        + repr(spec)
        + """
import torch

class Model:
    calls = 0

    def __init__(self, context):
        plan = context["plan"]
        device = context["device"]
        self.budget = {
            "resident_mib": plan["resident_mib"][device],
            "work_mib": plan["work_mib"][device],
            "margin_percent": plan["memory_profile"]["margin_percent"],
        }

    def __call__(self, task, data):
        self.calls += 1
        if data == "budget":
            return self.budget
        return [self.calls, data] if data is not None else None

    def predict_batch(self, task, inputs):
        self.calls += 1
        x = torch.empty(40 << 20, dtype=torch.uint8, device="cuda")
        x.fill_(1)
        torch.cuda.synchronize()
        del x
        torch.cuda.empty_cache()
        return [{"ok": value} for value in inputs]

def load_model(context):
    return Model(context)
"""
    )
    template = next(p for p in base_catalog["plans"] if p["model"] == "latent-denoiser")
    launcher = base_catalog["plugins"][template["plugin"]]["program"]
    config = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                ROOT / "src/products/muxrt/tools/catalog.py",
                package,
                "--gpu-only",
                "--python",
                launcher,
            ],
            text=True,
        )
    )
    env = os.environ | {"MUXRT_CACHE": str(folder / "spike-cache")}
    plan = config["plans"][0]
    device = plan["compute"][0]

    def start(sock, ok=True):
        return subprocess.run(
            [MUXRT, "start", sock, plan["id"]],
            check=ok,
            timeout=45,
            capture_output=True,
            text=True,
        )

    with serve(folder, config, env) as sock:
        start(sock)
        state = call(sock, {"instances": True})["instances"][plan["id"]]
        report = state["lifecycle"]["memory_profile"]
        observed = report["cases"][0]
        assert (
            observed["width"] == 2
            and observed["sample"]["peak_tensor_bytes"] >= 40 << 20
        )
        assert report["forward_extra_mib"] >= 40 and state["work_mib"][device] >= 52
        assert call(
            sock, {"id": "real", "model": "transient", "task": "predict", "input": 9}
        )["ok"] == [1, 9]
        request = {
            "id": "budget",
            "model": "transient",
            "task": "predict",
            "input": "budget",
        }
        expected = {
            "resident_mib": state["resident_mib"][device],
            "work_mib": state["work_mib"][device],
            "margin_percent": 30,
        }
        actual = call(sock, request)["ok"]
        assert actual == expected, (actual, expected)
    with serve(folder, config, env) as sock:
        start(sock)
        cached_state = call(sock, {"instances": True})["instances"][plan["id"]]
        assert cached_state["lifecycle"]["memory_profile"]["source"] == "cache"
        assert call(sock, request)["ok"] == expected

    def sdk_budget(environment):
        reply = subprocess.check_output(
            [SDK, folder / "catalog.json", plan["id"]],
            input=json.dumps(request) + "\n",
            env=environment,
            text=True,
            timeout=45,
        )
        return json.loads(reply)["ok"]

    assert sdk_budget(env) == expected
    cold_cache = folder / "sdk-cache"
    cold = sdk_budget(env | {"MUXRT_CACHE": str(cold_cache)})
    (file,) = (cold_cache / "memory-profiles").glob("*.json")
    sdk_report = json.loads(file.read_text())
    assert cold == {
        "resident_mib": (sdk_report["resident_with_pool_mib"] * 130 + 99) // 100,
        "work_mib": max(
            plan["work_mib"][device],
            (sdk_report["forward_extra_mib"] * 130 + 99) // 100,
        ),
        "margin_percent": 30,
    }
    # A changed deployment must recalibrate. A failed dummy case publishes no usable grant.
    plan["memory_profile"]["cases"] = [{"task": "predict", "inputs": [None]}]
    with serve(folder, config, env) as sock:
        failed = start(sock, False)
        assert failed.returncode and "profiling failed" in failed.stderr, failed
        resources = call(sock, {"resources": True})
        assert not resources["owners"], resources
    assert len(list((folder / "spike-cache/memory-profiles").glob("*.json"))) == 1
    return {
        "batch_width": 2,
        "transient_peak_mib": report["forward_extra_mib"],
        "declared_gpu_budget_mib": {
            "resident_mib": plan["resident_mib"][device],
            "work_mib": plan["work_mib"][device],
        },
        "service_worker_budget": actual,
        "cached_sdk_matches_service": True,
        "cold_sdk_worker_budget": cold,
        "first_real_call": 1,
        "failed_profile_released_grants": True,
        "failed_profile_cached": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        base = json.loads(args.catalog.read_text())
        report = trial(Path(temp), base)
        report["transient_regression"] = transient_trial(Path(temp), base)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
