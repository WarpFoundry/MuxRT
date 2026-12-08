"""Release a real GPU gate after both peer requests have been admitted."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory

from replays.benchmarks.decoder_contention.replay import stage_decision
from tests.harness.four_gpu_tasks import EVIDENCE, requests
from tests.harness.service import ROOT, call
from tests.runtime.delayed_worker_reply import wait_file
from tests.harness.package_checkpoints import measured_service


def trial(root, cfg, binary, jobs, env, rounds, warmup_calls=2):
    plans = [p["id"] for p in cfg["plans"][:2]]
    samples = []
    with measured_service(root, cfg, env, binary=binary) as (sock, digest), ThreadPoolExecutor(1) as pool:
        controls = {}
        for name, job in jobs.items():
            for i in range(warmup_calls):
                reply = call(sock, dict(job, id=f"warm-{name}-{i}"))
                if name in controls:
                    assert reply["ok"] == controls[name]
                controls[name] = reply["ok"]

        def receipts():
            state = call(sock, {"instances": True})["instances"]
            return {plan: {k: state[plan]["load_report"].get(k) for k in ("fixed_memory", "stage_bindings")}
                    for plan in plans}

        loaded = receipts()
        assert all(v["fixed_memory"]["receipt"]["backed_bytes"] > 0 for v in loaded.values())
        for i in range(rounds):
            gate = f"gate-{i}"
            active = pool.submit(call, sock, dict(id=gate, plan="holder", task="compute", trace=True,
                                                  input=dict(steps=1, gate=gate)))
            with ExitStack() as stack:
                release = root / ("admitted-" + gate)
                stack.callback(release.touch)
                wait_file(root / ("boundary-" + gate), 20)
                queued = {}
                for name, job in jobs.items():
                    conn = stack.enter_context(socket.socket(socket.AF_UNIX))
                    conn.settimeout(20)
                    conn.connect(str(sock))
                    conn.sendall(json.dumps({"submit": dict(job, id=f"{name}-{i}")}).encode() + b"\n")
                    stream = stack.enter_context(conn.makefile("rb"))
                    assert json.loads(stream.readline())["accepted"]
                    queued[name] = stream
                release.touch()
                held = active.result(timeout=20)
                assert held["ok"]["value"] == 1
                end = held["trace"][-1]["finish_us"]
                row = {}
                for name, stream in queued.items():
                    reply = json.loads(stream.readline())
                    assert reply["ok"] == controls[name]
                    turn, = reply["trace"]
                    assert end <= turn["dispatch_us"]
                    row[name] = dict(wait_after_release_us=turn["dispatch_us"] - end,
                                     finish_after_release_us=turn["finish_us"] - end)
                samples.append(row)
        assert receipts() == loaded
        hashes = {role: sha256(json.dumps(output, sort_keys=True).encode()).hexdigest()
                  for role, output in controls.items()}
        return dict(controller_sha256=digest, scheduler_policy=env["MUXRT_POLICY"], warmup_calls=warmup_calls,
                    output_sha256=hashes, receipts=loaded, samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("embedding", "wav", "worker", "binary", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--scheduler-policy", default="interactive", choices=("interactive", "interactive-measured"))
    parser.add_argument("--warmup-calls", type=int, choices=(1, 2), default=2,
                        help="one call activates the model, a second also supplies a warm opening sample")
    parser.add_argument("--cpu-peer", action="store_true",
                        help="queue an independent CPU request between the two GPU arrivals")
    parser.add_argument("--rounds", type=int, default=20)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    _, _, embed, _ = requests(args.wav, json.loads((EVIDENCE / "reference.json").read_bytes()))
    jobs = dict(embedding=dict(embed, priority=8, trace=True),
                decision=dict(model="decision-probe", task="decision", priority=8, trace=True,
                              input=dict(features=[0.0, 1.0])))
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        probe = stage_decision(root)
        env = dict(os.environ, MUXRT_POLICY=args.scheduler_policy, OMP_NUM_THREADS="4", HF_HUB_OFFLINE="1",
                   MUXRT_MODEL_PYTHON=str(args.worker.absolute()), MUXRT_CACHE=str(root / "cache"))
        deployment = root / "deploy.json"
        deployment.write_text(json.dumps(dict(models=[
            dict(path=str(p.resolve()), prewarm=False, outside_pool_mib=mib, worker_cpus=list(range(8)))
            for p, mib in ((args.embedding, 192), (probe, 768))])))
        cfg = json.loads(subprocess.check_output([sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", "--deployment", deployment], env=env))
        queue, = cfg["plans"][0]["compute"]
        assert cfg["plans"][1]["compute"] == [queue]
        cfg["plugins"]["holder"] = dict(program=str(args.worker.absolute()),
                                       args=[str(ROOT / "replays/scheduler/replica_yield.py"), "--worker"])
        cfg["plans"].append(dict(id="holder", model="holder", tasks=["compute"], compute=[queue],
                                 plugin="holder", resident_mib={queue: 512}, work_mib={}, session_mib={}))
        if args.cpu_peer:
            # Reserve both queue IDs until the three requests have reached the scheduler.
            # The holder still executes its counter on the GPU.
            cfg["plans"][-1]["compute"].append("cpu:0")
            cfg["plans"].append(dict(id="cpu-peer", model="cpu-peer", tasks=["compute"], compute=["cpu:0"],
                                     plugin="holder", resident_mib={"cpu:0": 128}, work_mib={}, session_mib={}))
            cpu = dict(plan="cpu-peer", task="compute", priority=8, trace=True, input=dict(steps=1))
            jobs = dict(embedding=jobs["embedding"], cpu=cpu, decision=jobs["decision"])
        result = trial(root, cfg, args.binary.resolve(), jobs, env, args.rounds, args.warmup_calls)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
