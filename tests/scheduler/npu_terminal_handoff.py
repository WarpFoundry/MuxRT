"""Route MNIST to its CPU replica while the preferred terminal NPU worker is busy."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import socket
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from tests.integration.service import call
from tests.plugins.intel_npu import tensor
from tests.plugins.npu_batch import package
from tests.runtime.package_checkpoints import measured_service
from tests.scheduler.arrival_yield import WORKER
from tests.scheduler.terminal_handoff import entered


CPU = """
import numpy as np
from onnx.reference import ReferenceEvaluator
from runtime.forward import SingleForward
from runtime.task_worker import serve

def load(plan):
    graph = ReferenceEvaluator(plan["options"]["onnx"])
    def predict(task, data):
        inputs = {k: np.array(t["values"], dtype=np.float32).reshape(t["shape"])
                  for k, t in data["tensors"].items()}
        return dict(tensors={k: dict(values=v.flatten().tolist()) for k, v in
                             zip(graph.output_names, graph.run(None, inputs), strict=True)})
    return SingleForward(predict)

serve(load)
"""


def trial(root, binary, fixture, pair, previous):
    folder = root / "model"
    folder.mkdir()
    catalog = package(folder, fixture, pair)
    (npu,) = catalog["plans"]
    npu.update(step_ms=1, max_sessions=4)
    for name, source in [("reference", CPU), ("background", WORKER)]:
        script = root / f"{name}.py"
        script.write_text(source)
        catalog["plugins"][name] = dict(
            program=sys.executable,
            args=[str(script)],
            env={"PYTHONPATH": os.environ["PYTHONPATH"]},
        )
        plan = dict(
            id=name,
            model=npu["model"] if name == "reference" else name,
            tasks=npu["tasks"] if name == "reference" else ["run"],
            plugin=name,
            compute=["cpu:0"],
            resident_mib={},
            session_mib={},
            work_mib={},
            step_ms=100,
            options={"onnx": str(fixture / "mnist-12.onnx")},
        )
        catalog["plans"].append(plan)
    dataset = fixture / "test_data_set_0"
    image = tensor(dataset / "input_0.pb")
    ((output, expected),) = tensor(dataset / "output_0.pb").items()

    def check(reply):
        values = reply["ok"]["tensors"][output]["values"]
        assert all(
            abs(a - b) <= 0.1 + 0.02 * abs(b)
            for a, b in zip(values, expected["values"], strict=True)
        )
        return max(abs(a - b) for a, b in zip(values, expected["values"], strict=True))

    job = dict(model=npu["model"], task=npu["tasks"][0], input={"tensors": image})
    env = dict(
        os.environ,
        MUXRT_CACHE=str(root / "cache"),
        MUXRT_COOPERATIVE_YIELD="1",
        MUXRT_POLICY=os.environ.get("MUXRT_POLICY", "interactive"),
    )
    gate = root / "segment"
    with (
        measured_service(root, catalog, env, binary=binary) as (sock, digest),
        ThreadPoolExecutor(2) as pool,
    ):
        check(call(sock, dict(job, id="warm", plan=npu["id"])))
        instance = call(sock, {"instances": True})["instances"][npu["id"]]
        pid = instance["host_cpu"]["pid"]
        assert Path(f"/proc/{pid}/exe").resolve(strict=True).name == "muxrt_npu"
        live = pool.submit(
            call,
            sock,
            dict(
                id="steps",
                plan="background",
                task="run",
                trace=True,
                input=dict(limit=8, gate=str(gate)),
            ),
        )
        entered(gate)
        # Hold only the test's own child so both device queues remain occupied at admission.
        os.kill(pid, signal.SIGSTOP)
        try:
            blocked = pool.submit(
                call, sock, dict(job, id="npu-forward", trace=True, plan=npu["id"])
            )
            until = monotonic() + 5
            while not any(
                o.get("request") == "npu-forward"
                for o in call(sock, {"resources": True})["owners"]
            ):
                assert monotonic() < until
                sleep(0.001)
            with socket.socket(socket.AF_UNIX) as client:
                client.settimeout(15)
                client.connect(str(sock))
                client.sendall(
                    json.dumps({"submit": dict(job, id="urgent", priority=8)}).encode()
                    + b"\n"
                )
                with client.makefile("r") as responses:
                    assert json.loads(responses.readline())["accepted"]
                    gate.touch()
                    foreground = json.loads(responses.readline())
            assert foreground["plan"] == "reference", foreground
            error = check(foreground)
            result = live.result(timeout=5)
            counts = [row["work"]["count"] for row in result["trace"]]
            assert result["ok"] == 8 and counts == ([8] if previous else [1, 7]), counts
            assert not blocked.done()
        finally:
            os.kill(pid, signal.SIGCONT)
            gate.touch()
        npu_result = blocked.result(timeout=10)
        npu_error = check(npu_result)

        def intervals(reply):
            return [{key: row[key] for key in ("dispatch_us", "yield_requested_us", "finish_us") if key in row}
                    for row in reply["trace"]]

        background_intervals = intervals(result)
        npu_intervals = intervals(npu_result)
        if any("yield_requested_us" in turn for turn in background_intervals):
            first, resumed = background_intervals
            assert first["dispatch_us"] <= first["yield_requested_us"] <= first["finish_us"]
            assert "yield_requested_us" not in resumed
        assert all("yield_requested_us" not in turn for turn in npu_intervals)
        return dict(
            controller_sha256=digest,
            scheduler_policy=env["MUXRT_POLICY"],
            preferred_device=npu["compute"][0],
            foreground_device="cpu:0",
            cpu_max_abs_error=error,
            npu_max_abs_error=npu_error,
            background_turns=counts,
            background_intervals=background_intervals,
            npu_intervals=npu_intervals,
        )


if __name__ == "__main__":
    binary, fixture, pair, output = map(Path, sys.argv[1:5])
    with TemporaryDirectory() as tmp:
        result = trial(
            Path(tmp),
            binary.resolve(),
            fixture.resolve(),
            pair.resolve(),
            "--previous" in sys.argv[5:],
        )
    if "--require-yield-trace" in sys.argv[5:]:
        assert "yield_requested_us" in result["background_intervals"][0]
    output.write_text(json.dumps(result, indent=2) + "\n")
