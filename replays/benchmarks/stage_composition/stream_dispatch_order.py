"""Observe two resident Whisper streams competing while a separate CPU queue holds hard deadlines."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import wave

from tests.harness.audio_input import open_voice, piece
from tests.harness.service import ROOT, call
from tests.runtime.delayed_worker_reply import wait_file
from tests.harness.package_checkpoints import measured_service
from replays.scheduler.serial_deadlines import submit


def wait_for_append(sock, ident):
    # A deliberately out-of-sequence append cannot consume an input. Once the
    # real append is queued the session is no longer waiting for a chunk.
    deadline = monotonic() + 5
    while monotonic() < deadline:
        result = call(sock, piece(ident, 9, 0, b"", False))
        if "not waiting for input" in result["error"]:
            return
        assert "expected input sequence 0" in result["error"], result
        sleep(.002)
    raise TimeoutError(f"input never accepted for {ident}")


def gates(config, worker, gpu):
    config["plugins"]["counter"] = dict(program=str(worker), args=[
        str(ROOT / "replays/scheduler/replica_yield.py"), "--worker"])
    for name, queue in (("cpu-gate", "cpu:0"), ("gpu-gate", gpu)):
        config["plans"].append(dict(
            id=name, model="counter", tasks=["compute"], compute=[queue], plugin="counter",
            resident_mib={queue: 128}, work_mib={}, session_mib={}, max_sessions=1))


def trial(root, binary, config, env, pcm, queue_deadline):
    with measured_service(root, config, env, binary=binary) as (sock, digest), ThreadPoolExecutor(4) as pool, ExitStack() as stack:
        plans = [p["id"] for p in config["plans"][:2]]
        streams = ["background", "audio"]
        for ident, plan in zip(streams, plans, strict=True):
            ready = call(sock, dict(open_voice(ident), plan=plan))
            assert ready.get("await_input"), ready
        state = call(sock, {"instances": True})["instances"]
        grants = [state[p]["load_report"]["fixed_memory"]["reserved_mib"] for p in plans]
        assert grants[0] == grants[1]
        bindings = [state[p]["load_report"]["stage_bindings"] for p in plans]
        assert bindings[0] == bindings[1]
        assert len({state[p]["host_cpu"]["pid"] for p in plans}) == 2
        active = {}
        replies = {}
        try:
            for name in ("cpu-gate", "gpu-gate"):
                request = dict(id=name, plan=name, task="compute", trace=True, input=dict(steps=1, gate=name))
                if name == "cpu-gate":
                    request["deadline_ms"] = 60000
                active[name] = pool.submit(call, sock, request)
                wait_file(root / ("boundary-" + name), 15)
            queued = None
            if queue_deadline:
                queued = submit(stack, sock, dict(id="queued", plan="cpu-gate", task="compute",
                                                  deadline_ms=60000, trace=True, input=dict(steps=1)))
            for ident in streams:
                request = piece(ident, 0, 0, pcm, True)
                if ident == "audio":
                    request["response_target_ms"] = 1
                replies[ident] = pool.submit(call, sock, request)
                wait_for_append(sock, ident)
            (root / "admitted-gpu-gate").touch()
            replies = {k: f.result() for k, f in replies.items()}
            assert not active["cpu-gate"].done()
        finally:
            for name in active:
                (root / ("admitted-" + name)).touch()
        gates_done = {name: f.result() for name, f in active.items()}
        assert all(reply["ok"]["value"] == 1 for reply in gates_done.values())
        inputs = {k: next(t for t in v["trace"] if "input_sequence" in t) for k, v in replies.items()}
        gpu_end = gates_done["gpu-gate"]["trace"][-1]["finish_us"]
        cpu_end = gates_done["cpu-gate"]["trace"][-1]["finish_us"]
        if queued is not None:
            reply = json.loads(queued.readline())
            assert reply["ok"]["value"] == 1 and reply["trace"][0]["dispatch_us"] >= cpu_end
        assert all(t["input_accepted_us"] < gpu_end <= t["dispatch_us"] < cpu_end for t in inputs.values())
        assert replies["audio"]["ok"] == replies["background"]["ok"]
        remaining = call(sock, {"resources": True})["owners"]
        assert all(o["kind"] != "session" for o in remaining)
        assert [next(o["reserved_mib"] for o in remaining if o["kind"] == "resident" and o["plan"] == p)
                for p in plans] == grants
        return dict(controller_sha256=digest, order=sorted(inputs, key=lambda k: inputs[k]["dispatch_us"]),
                    grants=grants, bindings=bindings[0], queued_cpu_deadline=queue_deadline,
                    gpu_release_us=gpu_end, cpu_finish_us=cpu_end, first_inputs=inputs, output=replies["audio"]["ok"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("speech", "wav", "worker", "previous", "current", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--queued-deadline", action="store_true", help="enqueue another hard deadline behind the CPU gate")
    parser.add_argument("--current-first", action="store_true", help="reverse the order of service starts")
    args = parser.parse_args()
    with wave.open(str(args.wav)) as audio:
        assert (audio.getnchannels(), audio.getframerate(), audio.getsampwidth()) == (1, 16000, 2)
        pcm = audio.readframes(audio.getnframes())
    with TemporaryDirectory() as directory:
        work = Path(directory)
        env = dict(os.environ, MUXRT_POLICY="interactive", MUXRT_MODEL_PYTHON=str(args.worker.absolute()),
                   MUXRT_CACHE=str(work / "cache"), OMP_NUM_THREADS="4", HF_HUB_OFFLINE="1")
        deployment = work / "deployment.json"
        deployment.write_text(json.dumps(dict(models=[dict(path=str(args.speech.resolve()), prewarm=False)])))
        config = json.loads(subprocess.check_output(
            [sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", "--deployment", deployment], env=env))
        plan, = config["plans"]
        config["plans"].append(dict(plan, id=plan["id"] + "-replica"))
        gates(config, args.worker.absolute(), plan["compute"][0])
        results = {}
        for name in (("current", "previous") if args.current_first else ("previous", "current")):
            root = work / name
            root.mkdir()
            results[name] = trial(root, getattr(args, name).resolve(), config, env, pcm, args.queued_deadline)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    assert results["previous"]["order"] == ["background", "audio"]
    assert results["current"]["order"] == ["audio", "background"]
    for key in ("output", "grants", "bindings"):
        assert results["current"][key] == results["previous"][key]


if __name__ == "__main__":
    main()
