"""Warm an installed native classifier without opening a user session."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter_ns
import tempfile

from tests.integration.gpu_instance_isolation import wait_for_state
from tests.plugins.intel_npu import sha, tensor
from tests.runtime.package_checkpoints import measured_service
from tests.integration.service import ROOT, call


def trial(fixture, native_worker=None, binary=ROOT / "target/release/muxrt", requests=0, warm_requests=0, trace_latency=False, worker_cpus=None, profile_package=False, sdk=ROOT / "target/release/examples/stream_input"):
    spec = json.loads((fixture / "intel-npu.json").read_text())
    dataset = fixture / "test_data_set_0"
    source = dataset / "input_0.pb"
    labels = dataset / "output_0.pb"
    upstream = json.loads((ROOT / "tests/evidence/intel-npu/gpu-npu.json").read_text())
    assert (
        sha(source) == upstream["upstream"][source.name]
        and sha(labels) == upstream["upstream"][labels.name]
    )
    image = tensor(source)
    (key,) = image
    (score_name,) = tensor(labels)
    expected = tensor(labels)[score_name]["values"]
    blank = dict(image[key], values=[0] * len(image[key]["values"]))
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copyfile(fixture / spec["blob"], root / spec["blob"])
        assert sha(root / spec["blob"]) == upstream["graph_sha256"]
        target = {
            field: {"cpu:0": spec[field]}
            for field in ("resident_mib", "session_mib", "work_mib")
        }
        target["load_work_mib"] = {"cpu:0": 16}
        target["provider_options"] = {
            k: spec[k] for k in ("blob", "ports", "min_graph_version", "pci_ids")
        }
        profiles = [
            dict(target, profile=name, warmup={"tensors": {key: x}})
            for name, x in [
                ("blank", blank),
                ("bad-shape", dict(blank, shape=[len(blank["values"])])),
            ]
        ]
        declaration = dict(
            abi=1,
            model="mnist-12",
            tasks=spec["tasks"],
            files=[spec["blob"]],
            targets={"intel-npu": profiles},
        )
        if native_worker:
            (root / "bin").mkdir()
            shutil.copyfile(native_worker, root / "bin/classify")
            declaration["files"].append("bin/classify")
            for profile in profiles:
                profile["native_worker"] = "bin/classify"
        (root / "muxrt_model.json").write_text(json.dumps(declaration))
        deployment = root / "deployment.json"
        model = dict(path=".", device="npu", prewarm=False)
        if worker_cpus:
            model["worker_cpus"] = worker_cpus
        deployment.write_text(json.dumps(dict(models=[model])))
        command = [sys.executable, ROOT / "products/muxrt/tools/catalog.py", "--deployment", deployment]
        if profile_package:
            if native_worker is None:
                raise ValueError("package profiling requires a native worker")
            command.extend(["--profile-device", "intel-npu"])
        config = json.loads(subprocess.check_output(command))
        plans = {p["profile"]: p for p in config["plans"]}
        good, bad = plans["blank"], plans["bad-shape"]
        if profile_package:
            for plan in plans.values():
                measurement = plan["options"]["npu_memory_profile"]
                assert measurement["worker_sha256"] == sha(native_worker)
                assert spec["sha256"] in measurement["graphs"]
                assert plan["options"]["blob"] == "@release/" + spec["blob"]
                assert config["plugins"][plan["plugin"]]["program"] == "@release/bin/classify"
        (device,) = good["compute"]
        counter = (
            Path("/sys/bus/pci/devices") / device.split(":", 1)[1] / "npu_busy_time_us"
        )
        env = dict(os.environ, MUXRT_CACHE=str(root / "cache"))
        before = int(counter.read_text())
        request = dict(
            id="digit",
            task=spec["tasks"][0],
            plan=good["id"],
            input={"tensors": image},
            trace=True,
        )
        latency_us = []
        breakdown = []
        with measured_service(root, dict(config, prewarm=[good["id"], bad["id"]]), env, binary=binary) as (sock, controller_digest):
            state = wait_for_state(
                sock, good["id"], lambda row: row["state"] == "ready"
            )
            delta = int(counter.read_text()) - before
            receipt = state["warmup_report"]
            if worker_cpus:
                assert os.sched_getaffinity(receipt["worker_pid"]) == set(worker_cpus)
            assert (
                delta > 0
                and receipt["completed_submissions"] == 1
                and receipt["submit_and_wait_us"] > 0
            )
            assert state["lifecycle"]["prewarm"]["report"] == receipt
            failure = wait_for_state(
                sock,
                bad["id"],
                lambda r: (
                    (r["lifecycle"] or {}).get("prewarm", {}).get("status") == "failed"
                ),
            )
            assert "input shape mismatch" in failure["lifecycle"]["prewarm"]["error"]
            owners = call(sock, {"resources": True})["owners"]
            assert [(o["kind"], o["plan"]) for o in owners] == [
                ("resident", good["id"])
            ]
            result = call(sock, request)
            info = result["trace"][-1]["resources"]
            assert (
                info["completed_submissions"] == 2
                and info["worker_pid"] == receipt["worker_pid"]
            )
            if native_worker:
                installed = Path(f"/proc/{info['worker_pid']}/exe").resolve(strict=True)
                assert (
                    installed.is_relative_to(root / "cache")
                    and installed.name == "classify"
                )
                assert sha(installed) == sha(native_worker)
                assert good["input_equals"] and good["input_optional"]
                (root / "bin/classify").unlink()
                (root / spec["blob"]).unlink()
            for i in range(-warm_requests, requests):
                job = dict(request, id=f"repeat-{i}", trace=trace_latency)
                start = perf_counter_ns()
                repeated = call(sock, job)
                elapsed_us = (perf_counter_ns() - start) / 1000
                if i >= 0:
                    latency_us.append(elapsed_us)
                    if trace_latency:
                        turn = repeated["trace"][-1]
                        breakdown.append(dict(
                            service_us=repeated["elapsed_ms"] * 1000,
                            queue_us=repeated["first_dispatch_ms"] * 1000,
                            dispatch_us=turn["finish_us"] - turn["dispatch_us"],
                            submit_and_wait_us=turn["resources"]["submit_and_wait_us"],
                        ))
                assert repeated["ok"] == result["ok"]
            values = result["ok"]["tensors"][score_name]["values"]
            assert len(values) == len(expected) and all(
                abs(a - b) <= 0.1 + 0.02 * abs(b) for a, b in zip(values, expected)
            )
            assert values.index(max(values)) == expected.index(max(expected))
        with subprocess.Popen([sdk, root / "catalog.json", good["id"]], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True, env=env) as process:
            sdk_digest = sha(Path(f"/proc/{process.pid}/exe"))
            response, _ = process.communicate(json.dumps(request) + "\n")
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, process.args, output=response)
        output = json.loads(response)
        assert output["ok"] == result["ok"]
        if profile_package:
            # A different release can decline calibration even when the system helper supports it.
            shutil.copyfile(fixture / spec["blob"], root / spec["blob"])
            executable = root / "bin/classify"
            # Replay the real profile with only its PCI device identity changed.
            wrong_queue = "npu:0000:ff:00.0"
            sample = good["options"]["npu_memory_profile"]["graphs"][spec["sha256"]]
            payload = json.dumps(dict(sample, ports=spec["ports"], queue=wrong_queue))
            executable.write_text(f"#!/usr/bin/env python3\nprint({payload!r})\n")
            rejected = subprocess.run(command, capture_output=True, text=True)
            queue_error = f"NPU profile queue {wrong_queue} differs from plan queue {device}"
            assert rejected.returncode and queue_error in rejected.stderr, rejected.stderr
            executable.write_text("#!/bin/sh\necho packaged-profiler-declined >&2\nexit 1\n")
            rejected = subprocess.run(command, capture_output=True, text=True)
            assert rejected.returncode and "packaged-profiler-declined" in rejected.stderr, rejected.stderr
        return dict(
            controller_sha256=controller_digest,
            revision=good["options"]["revision"],
            device=device,
            warmup_busy_delta_us=delta,
            warmup=receipt,
            first_request_submissions=info["completed_submissions"],
            label=values.index(max(values)),
            max_abs_error=max(abs(a - b) for a, b in zip(values, expected)),
            invalid_warmup=failure["lifecycle"]["prewarm"]["error"],
            sdk_matches_service=True, sdk_sha256=sdk_digest,
            **(dict(memory_profile=good["options"]["npu_memory_profile"],
                    fixed_grant=owners[0]["reserved_mib"],
                    mismatched_queue_error=queue_error, package_profile_refusal_propagated=True) if profile_package else {}),
            **({"worker_cpus": worker_cpus} if worker_cpus else {}),
            **({"breakdown": breakdown} if trace_latency else {}),
            **({"request_latency_us": latency_us, "warm_requests": warm_requests} if requests else {}),
            **(
                {"installed_worker_sha256": sha(native_worker)} if native_worker else {}
            ),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fixture", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--native-worker", type=Path)
    cli.add_argument("--binary", type=Path, default=ROOT / "target/release/muxrt")
    cli.add_argument("--sdk", type=Path, default=ROOT / "target/release/examples/stream_input")
    cli.add_argument("--measure-requests", type=int, default=0)
    cli.add_argument("--warm-requests", type=int, default=0)
    cli.add_argument("--trace-latency", action="store_true")
    cli.add_argument("--worker-cpus", type=int, nargs="+")
    cli.add_argument("--profile-package", action="store_true")
    a = cli.parse_args()
    a.output.write_text(json.dumps(trial(a.fixture, a.native_worker, a.binary.resolve(), a.measure_requests, a.warm_requests, a.trace_latency, a.worker_cpus, a.profile_package, a.sdk.resolve()), indent=2) + "\n")
