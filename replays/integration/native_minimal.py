"""Run a prepared projection in a Linux Landlock domain with only native dependencies."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import select
from threading import Event
import sys
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time

from replays.integration.native_batch_gpu import select_gemm
from tests.harness.service import ROOT, call


def sandbox(build, work):
    programs = {name: Path(shutil.which(name)) for name in ("nvidia-smi", "timeout", "awk", "sh")}
    programs.update(muxrt=build / "muxrt", sdk=build / "examples/stream_input")
    files = {"/bin/" + name: path for name, path in programs.items()}
    for binary in [*programs.values(), work / "model/bin/project"]:
        for line in subprocess.check_output(["ldd", binary], text=True).splitlines():
            if "not found" in line:
                raise RuntimeError(line)
            path = line.split("=>")[-1].strip().split()[0]
            if path.startswith("/"):
                files["/lib/" + Path(path).name if "=>" in line else path] = Path(path)
    for line in subprocess.check_output(["ldconfig", "-p"], text=True).splitlines():
        if "x86-64" in line and line.strip().startswith(("libcuda.so.1", "libnvidia-ml.so.1", "libnvidia-gpucomp.", "libnvidia-ptxjitcompiler.so.1")):
            files["/lib/" + line.split()[0]] = Path(line.split()[-1])
    forbidden = ("python", "torch", "onnx", "ggml", "openvino")
    assert not any(word in name.lower() for name in files for word in forbidden)
    command = [shutil.which("setpriv"), "--no-new-privs", "--landlock-access", "fs:execute,read-file,refer"]
    for path in {p.resolve() for p in files.values()} | {work}:
        command.extend(["--landlock-rule", f"path-beneath:execute,read-file:{path}"])
    command.extend(["--landlock-rule", f"path-beneath:refer:{work}"])
    for path in ["/dev", "/sys", "/proc", "/etc/ld.so.cache"]:
        command.extend(["--landlock-rule", f"path-beneath:read-file:{path}"])
    (work / "bin").mkdir()
    for name, path in programs.items():
        (work / "bin" / name).symlink_to(path.resolve())
    return command, {name: path.stat().st_size for name, path in files.items()}


def memory(pid, done):
    peak_rss = peak_gpu = 0
    while True:
        pending = [pid]
        group = set()
        rss = 0
        while pending:
            child = pending.pop()
            if child in group:
                continue
            group.add(child)
            root = Path(f"/proc/{child}")
            try:
                for children in root.glob("task/*/children"):
                    pending.extend(map(int, children.read_text().split()))
                for line in (root / "status").read_text().splitlines():
                    if line.startswith("VmRSS:"):
                        rss += int(line.split()[1])
            except (FileNotFoundError, ProcessLookupError):
                continue
        peak_rss = max(peak_rss, rss)
        rows = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                                        "--format=csv,noheader,nounits"], text=True, timeout=5)
        gpu = sum(int(mib) for owner, mib in (line.split(",") for line in rows.splitlines())
                  if int(owner) in group)
        peak_gpu = max(peak_gpu, gpu)
        if done.wait(.01):
            return dict(peak_rss_kib=peak_rss, peak_gpu_mib=peak_gpu)


def measure(work, command, opts, config, plan, mode, staged):
    if (work / "cache").exists():
        shutil.rmtree(work / "cache")
    sock = work / "engine.sock"
    sock.unlink(missing_ok=True)
    args = (["sdk", config, plan["id"], "--reuse"] if mode == "sdk"
            else ["muxrt", "serve", config, sock.name])
    job = dict(id="first", task="project", model="packed-projection", input=[1, 0, 3, 0])
    done = Event()
    record = {}
    start = time.monotonic()
    with subprocess.Popen(command + args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, **opts) as proc, ThreadPoolExecutor(1) as pool:
        sampling = pool.submit(memory, proc.pid, done)
        try:
            if mode == "sdk":
                proc.stdin.write(json.dumps(job) + "\n")
                proc.stdin.flush()
                assert select.select([proc.stdout], [], [], 30)[0], "SDK timeout"
                answer = json.loads(proc.stdout.readline())
            else:
                while not sock.exists():
                    assert proc.poll() is None and time.monotonic() - start < 30
                    time.sleep(.002)
                answer = call(sock, job, timeout=30)
            record["cold_ms"] = (time.monotonic() - start) * 1000
            assert answer.get("ok") == [-5, 9.5], answer
            record["output"] = answer["ok"]
            if mode == "service":
                report = call(sock, {"instances": True})["instances"][plan["id"]]["load_report"]
                record["reserved_mib"] = report["fixed_memory"]["reserved_mib"]
                if staged:
                    record["bindings"] = report["stage_bindings"]
                    assert record["bindings"] == {"project": {"single": "one-column-gemm"}}
            # Keep both runtimes resident through at least one post-reply sample.
            time.sleep(.08)
            done.set()
            record.update(sampling.result())
            assert record["peak_gpu_mib"] and record["peak_rss_kib"], record
        finally:
            done.set()
            proc.terminate()
    return record


def trial(build, worker, baseline, staged, reverse):
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        package = work / "model"
        (package / "bin").mkdir(parents=True)
        for name in ("muxrt_model.json", "weights.json"):
            shutil.copyfile(ROOT / "src/products/muxrt/examples/native_projection" / name, package / name)
        shutil.copy(worker, package / "bin/project")
        if staged:
            select_gemm(package / "muxrt_model.json")
        (work / "deploy.json").write_text(json.dumps({"models": [
            dict(path="model", device="gpu", max_sessions=4, prewarm=False)]}))
        command, files = sandbox(build, work)
        env = dict(LC_ALL="C", PATH=str(work / "bin"), HOME=str(work), MUXRT_CACHE=str(work / "cache"),
                   LD_LIBRARY_PATH=os.environ.get("LD_LIBRARY_PATH", ""))
        opts = dict(env=env, cwd=work)
        denied = subprocess.run(command + [sys.executable, "-V"], capture_output=True, **opts)
        assert denied.returncode and b"Permission denied" in denied.stderr, denied
        cat = json.loads(subprocess.check_output(command + ["muxrt", "resolve", "deploy.json"], **opts))
        plan, = cat["plans"]
        (work / "catalog.json").write_text(json.dumps(cat))
        result = dict(files=files, package_bytes=sum(p.stat().st_size for p in package.rglob("*") if p.is_file()))
        for mode in ("sdk", "service"):
            result[mode] = measure(work, command, opts, "deploy.json", plan, mode, staged)
        if baseline:
            # Older builds need Python to parse local deployments. Compare both on the
            # very same pre-resolved catalog, with no adapter in either timing interval.
            arms = [("baseline", baseline), ("candidate", build)]
            for arm, version in reversed(arms) if reverse else arms:
                shutil.rmtree(work / "bin")
                command, sizes = sandbox(version, work)
                result[arm] = {"host_bytes": sizes["/bin/muxrt"], "sdk_bytes": sizes["/bin/sdk"]}
                for mode in ("sdk", "service"):
                    result[arm][mode] = measure(work, command, opts, "catalog.json", plan, mode, staged)
                assert result[arm]["service"]["reserved_mib"] == result["service"]["reserved_mib"]
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--build", type=Path, default=ROOT / "target/release")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--staged", action="store_true")
    parser.add_argument("--rounds", type=int, default=1)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    runs = [trial(args.build, args.worker, args.baseline, args.staged, i % 2)
            for i in range(args.rounds)]
    args.output.write_text(json.dumps(runs, indent=2) + "\n")
