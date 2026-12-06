"""Replay frozen outputs through a Python worker, separating encoding from service latency."""

import argparse
from functools import partial
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from tests.integration.service import ROOT, call
from tests.runtime.package_checkpoints import measured_service


def payloads():
    path = ROOT / "tests/evidence/stage-composition/plugin-boundaries/encoder-shapes/mixed.json.gz"
    with gzip.open(path, "rt") as stream:
        run = json.load(stream)["control-c"]
    return dict(decision=run["decision_control"], speech=run["transcript"],
                generation=run["generation_tokens"], embedding=run["embedding_control"])


def encoding_bench(runtime, source, repeats, result_encoder=None):
    # Separate interpreters isolate each SDK's import namespace and serializer.
    sys.path.insert(0, str(runtime.parent))
    from runtime.task_worker import encode_reply
    from runtime.forward import forward_result
    options = {}
    if result_encoder:
        from runtime.worker_frames import bind_frame_encoder
        options["encoder"] = bind_frame_encoder(result_encoder)
    result = {}
    for name, value in json.loads(source.read_bytes()).items():
        reply = dict(ok=forward_result(value))
        encode = partial(encode_reply, "infer", {}, reply, None, **options)
        times = []
        for i in range(-10, repeats):
            start = perf_counter_ns()
            frame = encode()
            elapsed = perf_counter_ns() - start
            if i >= 0:
                times.append(elapsed / 1000)
        assert json.loads(frame) == reply
        result[name] = dict(us=times, wire_bytes=len(frame.encode("utf-8")) + 1)
    return result


def measure(runtime, controller, repeats, result_encoder=None):
    values = payloads()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        data = root / "values.json"
        data.write_text(json.dumps(values))
        (root / "model.py").write_text(
            "import json\nfrom pathlib import Path\n"
            "def load_model(context):\n"
            "    values = json.loads((context['root'] / 'values.json').read_bytes())\n"
            "    return lambda task, data: values[task]\n"
        )
        cpu = "cpu:0"
        plan = dict(id="frames", model="frames", tasks=list(values), compute=[cpu], plugin="py",
                    resident_mib={cpu: 1}, session_mib={}, work_mib={},
                    options=dict(entry=str(root / "model.py"), revision="fixture"))
        if result_encoder:
            plan["result_encoder"] = result_encoder
        catalog = dict(version=1, devices={cpu: 512}, plans=[plan], plugins={"py": dict(
            program=sys.executable, args=[str(runtime / "package_worker.py")])})
        env = dict(os.environ, MUXRT_CACHE=str(root / "cache"))
        timing = json.loads(subprocess.check_output([
            sys.executable, "-m", "tests.benchmarks.scheduler_ticks.worker_frames", "--encode",
            runtime, data, str(repeats), *([result_encoder] if result_encoder else [])], cwd=ROOT, env=env))
        service = {name: [] for name in values}
        with measured_service(root, catalog, env, binary=controller) as (sock, digest):
            for i in range(-8, repeats):
                for name, expected in values.items():
                    start = perf_counter_ns()
                    reply = call(sock, dict(id=f"{i}-{name}", task=name, input=None))
                    elapsed = (perf_counter_ns() - start) / 1000
                    assert reply.get("ok") == expected, (name, reply.get("error"))
                    if i >= 0:
                        service[name].append([elapsed, reply["work_ms"] * 1000])
        sources = [runtime / name for name in ("activation.py", "task_worker.py", "worker_frames.py", "worker_sessions.py")]
        return dict(result_encoder=result_encoder, controller_sha256=digest, cpu_affinity=sorted(os.sched_getaffinity(0)),
                    sources={p.name: sha256(p.read_bytes()).hexdigest() for p in sources if p.exists()},
                    payload_sha256=sha256(data.read_bytes()).hexdigest(), encoder=timing, service_us=service)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--encode"]:
        print(json.dumps(encoding_bench(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), *sys.argv[5:])))
    else:
        cli = argparse.ArgumentParser(description=__doc__)
        for field in ("runtime", "controller", "output"):
            cli.add_argument(field, type=Path)
        cli.add_argument("--repeats", type=int, default=200)
        cli.add_argument("--result-encoder", help="installed module:symbol selected in the worker plan")
        args = cli.parse_args()
        result = measure(args.runtime.resolve(), args.controller.resolve(), args.repeats, args.result_encoder)
        args.output.write_text(json.dumps(result) + "\n")
