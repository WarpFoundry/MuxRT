"""Measure CPU wall time across cooperative ticks on a single warm, idle instance."""

import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import socket
from statistics import median, quantiles
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from fixture import Worker

ROOT = Path(__file__).resolve().parents[3]


def local_job(job):
    backend = Worker()
    state = backend.open(job["task"], job["input"])
    for _ in range(job["input"]["steps"]):
        tick = backend.step(state)
    return tick["output"]


@contextmanager
def worker_job(folder, env):
    proc = subprocess.Popen([sys.executable, ROOT / "src/platform/python/runtime/task_worker.py", folder / "fixture.py"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)

    def call(message):
        proc.stdin.write(json.dumps(message) + "\n")
        proc.stdin.flush()
        return json.loads(proc.stdout.readline())["ok"]

    def run(job):
        call({"op": "open", "request": job})
        for _ in range(job["input"]["steps"]):
            tick = call({"op": "tick", "id": job["id"]})
        return tick["output"]

    try:
        call({"op": "load", "plan": {}})
        yield run
    finally:
        proc.stdin.close()
        proc.wait()


@contextmanager
def service_job(folder, binary, env, plans=1, *, expected_sha256=None, pin_plan=False, stage_provider=False):
    target = {"resident_mib": {"cpu:0": 32}, "session_mib": {}, "work_mib": {}}
    if stage_provider:
        contract = {"name": "advance", "version": 1}
        target["stage_composition"] = {
            "stages": {"decode": {"advance": {"requires": contract, "provider": "local"}}},
            "providers": {"local": {"offers": contract, "devices": ["cpu"], "memory_backings": ["unmanaged"]}},
        }
        target["stage_entrypoints"] = {"local": "fixture:advance"}
    manifest = {"abi": 1, "model": "tick-cost", "tasks": ["rsi-generate"], "files": ["fixture.py"],
                "entrypoint": "fixture:load", "targets": {"linux-host": target}}
    (folder / "muxrt_model.json").write_text(json.dumps(manifest))
    catalog = subprocess.check_output([sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", folder,
                                      "--device", "cpu:0", "--disable-device-plugin", "cuda",
                                      "--disable-device-plugin", "intel-npu"], env=env)
    path, ipc = folder / "catalog.json", folder / "service.sock"
    catalog = json.loads(catalog)
    plan, = catalog["plans"]
    for i in range(1, plans):
        catalog["plans"].append(dict(plan, id=f"peer-{i}", model=f"peer-{i}"))
    if pin_plan:
        # Put the live plan last to exercise lookups across the full catalog.
        catalog["plans"].append(catalog["plans"].pop(0))
    path.write_text(json.dumps(catalog))

    def run(job):
        if pin_plan:
            job = dict(job, plan=plan["id"])
        with socket.socket(socket.AF_UNIX) as connection:
            connection.settimeout(10)
            connection.connect(str(ipc))
            connection.sendall(json.dumps(job).encode() + b"\n")
            with connection.makefile("rb") as stream:
                return json.loads(stream.readline())["ok"]

    proc = subprocess.Popen([binary, "serve", path, ipc], env=env, stdout=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 5
        while not ipc.exists():
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("CPU benchmark service did not start")
            time.sleep(.01)
        if expected_sha256 is not None:
            actual = hashlib.sha256(Path(f"/proc/{proc.pid}/exe").read_bytes()).hexdigest()
            if actual != expected_sha256:
                raise ValueError("running service differs from the recorded executable")
        started = subprocess.run([binary, "start", ipc, plan["id"]], check=True,
                                 stdout=subprocess.PIPE if stage_provider else subprocess.DEVNULL)
        if stage_provider:
            assert json.loads(started.stdout)["load_report"]["stage_bindings"] == {"decode": {"advance": "local"}}
        yield run
    finally:
        proc.terminate()
        proc.wait()


def sample(run, steps, requests, warmups=1):
    intervals, ingress, egress, wall = [], [], [], []
    for i in range(-warmups, requests):
        job = {"id": f"sample-{i}", "model": "tick-cost", "task": "rsi-generate", "input": {"steps": steps}}
        start = time.perf_counter_ns()
        stamps = run(job)
        end = time.perf_counter_ns()
        if len(stamps) != steps or not start <= stamps[0] <= stamps[-1] <= end:
            raise ValueError("unaligned model and client clocks")
        if i >= 0:
            intervals.extend((b - a) / 1000 for a, b in zip(stamps, stamps[1:]))
            ingress.append((stamps[0] - start) / 1000)
            egress.append((end - stamps[-1]) / 1000)
            wall.append((end - start) / 1e6)
    return {"tick_intervals": len(intervals), "inter_tick_median_us": median(intervals),
            "inter_tick_p95_us": quantiles(intervals, n=100, method="inclusive")[94],
            "first_tick_median_us": median(ingress), "return_median_us": median(egress),
            "request_median_ms": median(wall), "request_ms": wall, "first_tick_us": ingress}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--muxrt", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--requests", type=int, default=29)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--plans", type=int, default=1, help="total catalog plans, including unrequested peers")
    parser.add_argument("--pin-plan", action="store_true", help="select the last catalog plan by ID on service requests")
    parser.add_argument("--stage-provider", action="store_true", help="bind the same step via a release-local provider")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 2 or args.requests < 2:
        parser.error("steps and requests must each be at least two")
    if args.warmups < 0:
        parser.error("warmups must be nonnegative")
    if args.plans < 1:
        parser.error("plans must be positive")
    binary = args.muxrt.resolve()
    report = {"protocol": "warm-noop-cpu-tick-v1", "steps": args.steps, "requests": args.requests, "plans": args.plans, "warmups": args.warmups,
              "python": platform.python_version(), "kernel": platform.release(),
              "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(), "roles": {}}
    if args.stage_provider:
        report["stage_provider"] = True
    if args.pin_plan:
        report["pinned_plan"] = True
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        shutil.copyfile(Path(__file__).with_name("fixture.py"), folder / "fixture.py")
        env = dict(os.environ, MUXRT_CACHE=str(folder / "cache"), CUDA_VISIBLE_DEVICES="")
        methods = {"local": nullcontext(local_job), "isolated_worker": worker_job(folder, env),
                   "service": service_job(folder, binary, env, args.plans, expected_sha256=report["binary_sha256"], pin_plan=args.pin_plan,
                                          stage_provider=args.stage_provider)}
        for name, manager in methods.items():
            with manager as run:
                report["roles"][name] = sample(run, args.steps, args.requests, args.warmups)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
