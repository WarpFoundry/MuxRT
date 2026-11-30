"""Replay an upstream MNIST sample and a concurrent CUDA generation through the product entry points."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

from onnx import TensorProto, numpy_helper

from tests.integration.service import ROOT, call, chat
from tests.runtime.host_park import wait_owners


def tensor(path):
    t = TensorProto()
    t.ParseFromString(path.read_bytes())
    return {t.name: dict(shape=list(t.dims), values=numpy_helper.to_array(t).flatten().tolist())}


def classify_sample(sock, npu, sample):
    counter = (
        Path("/sys/bus/pci/devices")
        / npu["compute"][0].split(":", 1)[1]
        / "npu_busy_time_us"
    )
    before = int(counter.read_text())
    reply = call(
        sock,
        {
            "plan": npu["id"],
            "id": "image",
            "task": npu["tasks"][0],
            "input": {"tensors": tensor(sample / "input_0.pb")},
        },
    )
    ((name, expected),) = tensor(sample / "output_0.pb").items()
    out = reply["ok"]["tensors"][name]
    delta = int(counter.read_text()) - before
    values, oracle = out["values"], expected["values"]
    assert delta > 0 and out["shape"] == expected["shape"]
    assert all(
        abs(a - b) <= 0.1 + 0.02 * abs(b)
        for a, b in zip(values, oracle, strict=True)
    )
    digit = values.index(max(values))
    assert digit == oracle.index(max(oracle))
    return digit, delta


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trial(catalog, folder):
    cat = json.loads(catalog.read_text())
    npu = next(p for p in cat["plans"] if p["plugin"] == "intel-npu")
    gpu = next(p for p in cat["plans"] if p["model"] == "Qwen3.5-0.8B" and p["compute"][0].startswith("cuda:"))
    dataset = folder / "test_data_set_0"
    inputs = tensor(dataset / "input_0.pb")
    expected = tensor(dataset / "output_0.pb")
    digit = dict(id="digit", task=npu["tasks"][0], model=npu["model"], plan=npu["id"],
                 devices=npu["compute"], input={"tensors":inputs}, trace=True)
    counter = Path("/sys/bus/pci/devices") / npu["compute"][0].split(":",1)[1] / "npu_busy_time_us"
    def busy():
        return int(counter.read_text())
    before = busy()
    sdk = subprocess.check_output([ROOT/"target/release/examples/stream_input",catalog,npu["id"]],
                                  text=True,input=json.dumps(digit)+"\n")
    output = json.loads(sdk)["ok"]["tensors"]
    after_sdk = busy()
    assert output.keys() == expected.keys()
    name, = expected.keys()
    x, y = output[name]["values"], expected[name]["values"]
    assert output[name]["shape"] == expected[name]["shape"]
    assert len(x) == len(y) and all(abs(a-b) <= .1 + .02*abs(b) for a,b in zip(x,y))
    label = x.index(max(x))
    assert label == y.index(max(y)) and after_sdk > before
    with tempfile.TemporaryDirectory() as tmp:
        address = Path(tmp)/"service.sock"
        server = subprocess.Popen([ROOT/"target/release/muxrt","serve",catalog,address],start_new_session=True)
        try:
            for _ in range(500):
                if address.exists(): break
                assert server.poll() is None
                time.sleep(.01)
            first = call(address,digit)
            assert first["ok"]["tensors"] == output,first
            t = first["trace"][-1]["resources"]
            after_service = busy()
            assert after_service > after_sdk
            bad = dict(digit,id="bad",input={"tensors":{k:dict(v,shape=[len(v["values"])]) for k,v in inputs.items()}})
            rejected = call(address,bad)
            assert "shape mismatch" in rejected.get("error",""),rejected
            auto = {k:v for k,v in digit.items() if k not in ("plan","devices")}
            assert call(address,dict(auto,id="route"))["plan"] == npu["id"]
            job = chat("generate","List the countries of the world in alphabetical order.",48)
            job.update(plan=gpu["id"],devices=gpu["compute"])
            reference = call(address,dict(job,id="gpu-alone"))["ok"]
            busy_start = busy()
            with ThreadPoolExecutor(1) as pool:
                active = pool.submit(call,address,job)
                wait_owners(address,"session",[job["id"]])
                rows = [call(address,dict(digit,id=f"digit-{i}")) for i in range(16)]
                assert all(r["ok"]["tensors"] == output for r in rows)
                measured = busy()
                assert measured > busy_start
                assert not active.done()
                # Terminate only this trial's NPU worker; keep the GPU request in flight.
                pid = rows[-1]["trace"][-1]["resources"]["worker_pid"]
                assert Path(f"/proc/{pid}/exe").resolve() == Path(cat["plugins"][npu["plugin"]]["program"]).resolve()
                os.kill(pid,signal.SIGKILL)
                completed = active.result()
                assert completed["ok"] == reference
            # A service may observe the idle worker's exit on its next command.
            recoveries = []
            for i in range(8):
                reply = call(address,dict(digit,id=f"after-exit-{i}"))
                if "ok" in reply: break
                recoveries.append(reply.get("error"))
                time.sleep(.3)
            assert reply["ok"]["tensors"] == output
            new_pid = reply["trace"][-1]["resources"]["worker_pid"]
            assert new_pid != pid
            with ThreadPoolExecutor(1) as pool:
                interrupted = pool.submit(call,address,dict(job,id="gpu-exit"))
                wait_owners(address,"session",["gpu-exit"])
                workers = set()
                for children in Path(f"/proc/{server.pid}/task").glob("*/children"):
                    workers.update(children.read_text().split())
                runner = cat["plugins"][gpu["plugin"]]["args"][0].encode()
                gpu_pids = [int(p) for p in workers if Path(f"/proc/{p}/cmdline").exists()
                            and runner in Path(f"/proc/{p}/cmdline").read_bytes().split(b"\0")]
                assert len(gpu_pids) == 1, workers
                os.kill(gpu_pids[0], signal.SIGKILL)
                gpu_failure = interrupted.result()
                assert "error" in gpu_failure
                healthy = call(address,dict(digit,id="survives-gpu-exit"))
                assert healthy["ok"]["tensors"] == output
                assert healthy["trace"][-1]["resources"]["worker_pid"] == new_pid
            npu_steps = [r["trace"][-1] for r in rows]
            gpu_steps = completed["trace"]
            overlap = sum(max(0,min(a["finish_us"],b["finish_us"])-max(a["dispatch_us"],b["dispatch_us"]))
                          for a in npu_steps for b in gpu_steps)
            assert overlap > 0
            def p95(field):
                return sorted(r[field] for r in rows)[math.ceil(.95*len(rows))-1]
            return dict(
                device=npu["compute"][0],driver=cat["compute_devices"][npu["compute"][0]],
                gpu=gpu["compute"][0],shared_domain=npu["resident_mib"],graph_sha256=npu["options"]["sha256"],
                upstream={p.name:sha(p) for p in [folder/"mnist-12.onnx",dataset/"input_0.pb",dataset/"output_0.pb"]},
                tolerance=dict(atol=.1,rtol=.02),output=output,reference=expected,predicted=label,
                max_abs=max(abs(a-b) for a,b in zip(x,y)),sdk_busy_delta_us=after_sdk-before,
                service_busy_delta_us=after_service-after_sdk,cold_service_elapsed_ms=first["elapsed_ms"],
                cold_service_telemetry=t,auto_plan=npu["id"],invalid_shape_error=rejected["error"],
                concurrent=dict(requests=len(rows),npu_busy_delta_us=measured-busy_start,
                                gpu_tokens=completed["ok"]["token_ids"],gpu_matches_reference=True,
                                gpu_step_resources=gpu_steps[-1]["resources"],
                                service_dispatch_overlap_us=overlap,first_dispatch_p95_ms=p95("first_dispatch_ms"),
                                elapsed_p95_ms=p95("elapsed_ms"),npu_steps=npu_steps,
                                gpu_steps=[{k:s[k] for k in ("dispatch_us","finish_us","phase")} for s in gpu_steps]),
                isolation=dict(terminated_npu_pid=pid,reloaded_npu_pid=new_pid,errors_before_recovery=recoveries,
                               inflight_gpu_matches_alone=True,gpu_worker_error=gpu_failure["error"],
                               npu_survived_gpu_exit=True))
        finally:
            try: os.killpg(server.pid,signal.SIGTERM)
            except ProcessLookupError: pass
            server.wait(timeout=15)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog",type=Path)
    parser.add_argument("mnist",type=Path)
    args=parser.parse_args()
    print(json.dumps(trial(args.catalog,args.mnist),indent=2))
