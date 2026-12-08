"""Exercise provider-scoped sampling, real external VRAM pressure and admission recovery."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from tests.runtime.package_checkpoints import serve
from tests.integration.service import ROOT, call

RELEASE = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")).resolve() / "release"
CPU = "cpu:0"
SCORE = {"task": "score", "model": "probe-test", "input": {"x": 21}}


def check_host_domain():
    from unittest.mock import patch
    from plugins.devices.host.device_plugin import available_memory, probe

    for available in (8192, 4096):
        meminfo = f"MemTotal: 16384 kB\nMemAvailable: {available} kB\n"
        with patch.object(Path, "read_text", return_value=meminfo):
            assert probe()["domains"] == {CPU: 16}
            assert available_memory() == {CPU: available // 1024}


def package(folder, targets):
    model = folder / "test-model"
    model.mkdir()
    spec = {
        "abi": 1,
        "model": "probe-test",
        "tasks": ["score"],
        "files": [],
        "targets": targets,
    }
    (model / "muxrt_model.py").write_text(
        "MUXRT_MODEL = "
        + repr(spec)
        + "\ndef load_model(context):\n    return lambda task, x: x['x'] * 2\n"
    )
    return model


def catalog(*args):
    return json.loads(
        subprocess.check_output([sys.executable, ROOT / "products/muxrt/tools/catalog.py", "--legacy-elastic", *args])
    )


def wait_domain(sock, domain, predicate, timeout=12):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        row = call(sock, {"resources": True})["domains"][domain]
        if predicate(row):
            return row
        time.sleep(0.025)
    raise TimeoutError((domain, row))


def set_control(path, value):
    tmp = path.with_suffix(".next")
    tmp.write_text(value)
    tmp.replace(path)


def cap_provider(root, config, domain):
    cap = root / "available"
    set_control(cap, "unlimited")
    probe = next(
        p["command"] for p in config["memory_probes"].values() if domain in p["domains"]
    )
    wrapper = root / "cap.py"
    wrapper.write_text("""import json, subprocess, sys
domain, cap = sys.argv[1:3]
sample = json.loads(subprocess.check_output(sys.argv[3:]))
limit = open(cap).read()
if limit != "unlimited":
    sample[domain] = min(sample[domain], int(limit))
print(json.dumps(sample))
""")
    probe.update(
        args=[str(wrapper), domain, str(cap), probe["program"], *probe.get("args", [])],
        program=sys.executable,
    )
    return cap


def plugin_trial(folder):
    provider = folder / "provider.py"
    control = folder / "available"
    provider.write_text("""import sys, time
from pathlib import Path
PLUGIN_ID = "test-memory"
DEVICE_ABI = 1
def probe():
    domains = {"test:0":128, "test:1":128}
    return {"domains":domains, "compute":{k:{"ready":True,"memory_domains":[k]} for k in domains},
            "memory_probe":{"program":sys.executable,"args":[__file__,str(Path(__file__).with_name("available"))]}}
if __name__ == "__main__":
    report = Path(sys.argv[1]).read_text()
    if report == "hang": time.sleep(20)
    print(report)
""")
    costs = {
        "resident_mib": {"$device": 16},
        "session_mib": {"$device": 1},
        "work_mib": {"$device": 4},
    }
    model = package(folder, {"linux-host": costs, "test-memory": costs})
    cat = catalog(model, "--device-plugin", provider, "--disable-device-plugin", "cuda")
    plans = {p["compute"][0]: p["id"] for p in cat["plans"]}
    cat["prewarm"] = [plans["test:0"], plans[CPU]]
    set_control(control, "hang")
    with serve(folder, cat, dict(os.environ, MUXRT_CACHE=str(folder / "cache")), binary=RELEASE / "muxrt") as sock:
        host = wait_domain(sock, CPU, lambda r: r.get("probe_state") == "ready")
        healthy = call(sock, dict(SCORE, id="healthy", devices=[CPU]))
        assert healthy["ok"] == 42 and healthy["plan"] == plans[CPU]
        failed = wait_domain(sock, "test:0", lambda r: r.get("probe_state") == "failed")
        assert failed["grantable_mib"] == 0 and failed["observed_free_mib"] is None
        assert "timed out" in failed["probe_error"]
        with ThreadPoolExecutor(1) as clients:
            delayed = clients.submit(
                call,
                sock,
                dict(SCORE, id="delayed", devices=["test:0"], deadline_ms=12000),
            )
            set_control(control, '{"test:1":128,"cpu:0":0}')
            partial = wait_domain(
                sock, "test:0", lambda r: "missing test:0" in r.get("probe_error", "")
            )
            sibling = call(sock, dict(SCORE, id="sibling", devices=["test:1"]))
            assert (
                sibling["ok"] == 42
                and sibling["plan"] == plans["test:1"]
                and not delayed.done()
            )
            assert (
                call(sock, {"resources": True})["domains"][CPU]["observed_free_mib"] > 0
            )
            set_control(control, '{"test:0":128,"test:1":128}')
            resumed = delayed.result(timeout=10)
            assert resumed["ok"] == 42 and resumed["plan"] == plans["test:0"]
        return {
            "host_provider": host["probe_provider"],
            "timeout": failed["probe_error"],
            "missing": partial["probe_error"],
            "host_and_sibling_completed": True,
            "recovered_queued_result": resumed["ok"],
        }


@contextmanager
def gpu_allocation(python, uuid):
    """Keep an external CUDA context alive while resizing one real allocation."""
    code = """import sys, torch
torch.empty(1, dtype=torch.uint8, device="cuda").fill_(1)
torch.cuda.synchronize()
torch.cuda.empty_cache()
print("ready", flush=True)
for line in sys.stdin:
    size = int(line) * 1048576
    tensor = torch.empty(size, dtype=torch.uint8, device="cuda").fill_(1)
    torch.cuda.synchronize()
    print(tensor.nbytes, flush=True)
    # Keep this allocation until the parent requests its release.
    sys.stdin.readline()
    del tensor
    torch.cuda.empty_cache()
    print("released", flush=True)
"""
    with subprocess.Popen(
        [python, "-c", code],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=uuid),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as owner:

        @contextmanager
        def reserve(mib):
            owner.stdin.write(f"{mib}\n")
            owner.stdin.flush()
            assert int(owner.stdout.readline()) == mib * 1048576
            try:
                yield
            finally:
                owner.stdin.write("release\n")
                owner.stdin.flush()
                assert owner.stdout.readline().strip() == "released"

        try:
            assert owner.stdout.readline().strip() == "ready"
            yield reserve
        finally:
            owner.stdin.close()
            owner.wait(timeout=15)


@contextmanager
def occupy_gpu(python, uuid):
    with gpu_allocation(python, uuid) as reserve, reserve(512):
        yield


def wait_while_blocked(sock, device, need, pressure, future):
    last_age = pressure["probe_age_ms"]
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        row = call(sock, {"resources": True})["domains"][device]
        assert row["observed_free_mib"] < need and not future.done()
        if row["probe_age_ms"] < last_age:
            return
        last_age = row["probe_age_ms"]
        time.sleep(0.05)
    raise TimeoutError("no second low sample")


def continuation_trial(folder, cat, gpu, device, env, request, reference, python, idle_free):
    # Force fixed-workspace scheduling, including input continuation after a safe point.
    gpu.pop("batch_work_mib")
    gpu.pop("phase_work_mib")
    gpu.pop("step_batch")
    need = idle_free - 640
    gpu["work_mib"][device] = need
    with serve(folder, cat, env, binary=RELEASE / "muxrt") as sock:
        for session in ("keep", "drop"):
            partial = call(sock, dict(request, task="guided-latent", id=session))
            assert partial["partial"] == {"completed_noise_steps": 1}
        before = wait_domain(sock, device, lambda r: r["grantable_mib"] >= need)
        with ThreadPoolExecutor(1) as clients:
            with occupy_gpu(python, device.split(":", 1)[1]):
                pressure = wait_domain(
                    sock, device, lambda r: r["observed_free_mib"] < need
                )
                future = clients.submit(
                    call,
                    sock,
                    {
                        "append_input": "keep",
                        "chunk": {
                            "sequence": 0,
                            "end": True,
                            "data": {"offset": [0, 0]},
                        },
                    },
                )
                cancel = call(sock, {"cancel": "drop"})
                assert cancel["cancel_requested"]
                wait_while_blocked(sock, device, need, pressure, future)
                owners = call(sock, {"resources": True})["owners"]
                assert {r.get("request") for r in owners if r["kind"] == "session"} == {
                    "keep"
                }
            response = future.result(timeout=15)
            assert response["ok"] == reference and response["plan"] == gpu["id"]
    return {
        "before": before,
        "under_pressure": pressure,
        "injected_fixed_workspace_mib": need,
        "cancelled_sibling_released": True,
        "continued_from_step": 1,
        "reference_match": True,
    }


def gpu_trial(folder, python):
    costs = {"resident_mib": {CPU: 32}, "session_mib": {}, "work_mib": {CPU: 1}}
    cpu = package(folder, {"linux-host": costs})
    args = (cpu, ROOT / "products/muxrt/examples/latent_denoiser", "--python", python)
    idle = catalog(*args)
    device, = next(p["compute"] for p in idle["plans"] if p["model"] == "latent-denoiser")
    probe = idle["memory_probes"]["cuda"]["command"]

    def free_memory():
        return json.loads(subprocess.check_output([probe["program"], *probe["args"]]))[device]

    idle_free = free_memory()
    with occupy_gpu(python, device.split(":", 1)[1]):
        held_free = free_memory()
        cat = catalog(*args)
    assert idle_free - held_free >= 500
    # NVIDIA reports whole MiB for each counter separately.
    assert abs(cat["devices"][device] - idle["devices"][device]) <= 1
    gpu = next(p for p in cat["plans"] if p["model"] == "latent-denoiser")
    (device,) = gpu["compute"]
    request = {
        "task": "sample-latent",
        "model": gpu["model"],
        "input": {"noise": [0.5, -0.25]},
        "trace": True,
    }
    env = dict(os.environ, MUXRT_CACHE=str(folder / "cache"))
    path = folder / "sdk.json"
    path.write_text(json.dumps(cat))
    reference = json.loads(
        subprocess.check_output(
            [RELEASE / "examples/stream_input", path, gpu["id"]],
            input=json.dumps(dict(request, id="reference")) + "\n",
            env=env,
            text=True,
        )
    )["ok"]
    # Put the admission threshold within 256 MiB of the independently sampled idle VRAM.
    # The tiny model's actual allocations stay unchanged.
    original_resident = gpu["resident_mib"][device]
    gpu["resident_mib"][device] = idle_free - 256
    assert gpu["resident_mib"][device] > 0
    need = (
        gpu["resident_mib"][device]
        + gpu["session_mib"][device]
        + gpu["batch_work_mib"][0][device]
    )
    with serve(folder, cat, env, binary=RELEASE / "muxrt") as sock:
        before = wait_domain(sock, device, lambda r: r["grantable_mib"] >= need)
        with ThreadPoolExecutor(1) as clients:
            with occupy_gpu(python, device.split(":", 1)[1]):
                pressure = wait_domain(
                    sock, device, lambda r: r["grantable_mib"] < need
                )
                assert (
                    before["observed_free_mib"] - pressure["observed_free_mib"] >= 500
                )
                future = clients.submit(
                    call, sock, dict(request, id="wait-gpu", deadline_ms=20000)
                )
                healthy = call(sock, dict(SCORE, id="cpu-while-waiting"))
                assert healthy["ok"] == 42
                wait_while_blocked(sock, device, need, pressure, future)
                assert (
                    call(sock, {"instances": True})["instances"][gpu["id"]]["state"]
                    == "unloaded"
                )
            result = future.result(timeout=15)
            assert result["ok"] == reference and result["plan"] == gpu["id"], result
        report = {
            "device": device,
            "external_tensor_mib": 512,
            "capacity_at_discovery_mib": cat["devices"][device],
            "free_at_discovery_mib": held_free,
            "before": before,
            "under_pressure": pressure,
            "injected_resident_bound_mib": gpu["resident_mib"][device],
            "cold_admission_mib": need,
            "first_dispatch_ms": result["first_dispatch_ms"],
            "result": result["ok"],
            "cpu_result_while_waiting": healthy["ok"],
            "reference_match": True,
        }

    gpu["resident_mib"][device] = original_resident
    report["active_session"] = continuation_trial(
        folder, cat, gpu, device, env, request, reference, python, idle_free
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("python", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    check_host_domain()
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as gpu:
        report = {
            "provider": plugin_trial(Path(tmp)),
            "cuda": gpu_trial(Path(gpu), str(args.python.resolve())),
        }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
