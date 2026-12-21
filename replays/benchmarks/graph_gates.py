"""Compare plans or CUDA workers for the same exported decoder."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import select
import shutil
from statistics import median
import subprocess
import sys
import tempfile
import time


def session(stack, host, folder, tuning_cache=None, *, cache_dir=None):
    env = dict(os.environ, MUXRT_CACHE=str(tuning_cache or cache_dir or folder/"cache"),
               MUXRT_GRAPH_TUNING="reuse" if tuning_cache else "off")
    for key in ("PYTHONPATH", "MUXRT_MEASURE_WORKER_STEPS", "EDGE_MEASURE_WORKER_STEPS"):
        env.pop(key, None)
    deploy = folder/"deploy.json"
    plan, = json.loads(subprocess.check_output([host, "resolve", deploy], env=env))["plans"]
    command = [host.parent/"examples"/"stream_input", deploy, plan["id"], "--reuse"]
    proc = stack.enter_context(subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE))

    def exchange(message):
        data = (json.dumps(message)+"\n").encode()
        start = time.perf_counter_ns()
        proc.stdin.write(data)
        proc.stdin.flush()
        if not select.select([proc.stdout], [], [], 60)[0]:
            proc.kill()
            raise TimeoutError("SDK response")
        line = proc.stdout.readline()
        elapsed = (time.perf_counter_ns()-start)/1e6
        return json.loads(line), elapsed

    return exchange


def _generate(exchange, prompt):
    first, prefill = exchange(dict(id="paired", task="forward", model="graph",
        input=dict(token_ids=prompt, max_new_tokens=1, more_generation=True)))
    rest, decode = exchange(dict(sequence=0, end=True, data=dict(max_new_tokens=16)))
    ids = rest["ok"]["token_ids"]
    if len(ids) != 17 or first["partial"]["token_ids"] != ids[:1]:
        raise ValueError("invalid streamed generation")
    return ids, dict(first_ms=prefill, next16_ms=decode)


def paired_timings(sessions, prompt, *, repeat=False):
    """Optionally record an immediate second request on each persistent SDK session."""
    modes, samples = tuple(sessions), []
    expected = None
    previous = None
    for pair in range(-4, 24):
        for mode in modes if pair % 2 == 0 else modes[::-1]:
            exchange = sessions[mode]
            ids, timing = _generate(exchange, prompt)
            if expected is None:
                expected = ids
            if ids != expected:
                raise ValueError("inconsistent paired generation")
            if repeat:
                repeated, second = _generate(exchange, prompt)
                if repeated != expected:
                    raise ValueError("inconsistent repeated generation")
                timing.update(previous=previous, repeat=second)
                previous = mode
            if pair >= 0:
                samples.append(dict(pair=pair, mode=mode, **timing))

    timings = {mode: {key: median(s[key] for s in samples if s["mode"] == mode)
                      for key in ("first_ms", "next16_ms")} for mode in modes}
    return expected, timings, samples


def main():
    import torch
    from builders.graph.frontends import torch_graph, onnx_graph
    from .graph_checkpoint import run

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "worker", "optimizer", "source"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--baseline-worker", type=Path,
                        help="compare two workers with the same optimized plan instead of toggling fusion")
    args = parser.parse_args()
    torch.set_num_threads(2)
    graph = (torch_graph if args.source.suffix == ".pt2" else onnx_graph)(args.source)
    prompt = list(range(16))
    modes = ("baseline", "candidate") if args.baseline_worker else ("plain", "fused")
    workers = [args.baseline_worker or args.worker, args.worker]
    counts, sessions = {}, {}
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        root = Path(tmp)
        base = root/"base"
        graph.package(base, args.worker)
        for mode, worker in zip(modes, workers, strict=True):
            path = root/f"{mode}.json"
            subprocess.run([sys.executable, "-I", args.optimizer, base, path, "--greedy"] +
                           (["--no-fusion"] if mode == "plain" else []), check=True)
            plan = json.loads(path.read_text())
            graph.package(root/mode, args.worker, plan=plan)
            if worker != args.worker:
                # Older controls predate offline inspection. Hold the deployment
                # fixed and let each binary independently validate it at load.
                shutil.copy2(worker, root/mode/"package/worker")
            target = json.loads((root/mode/"package/muxrt_model.json").read_text())["targets"]["cuda"]
            phase = target["execution_plan"]["tasks"]["forward"]["phases"]["prefill"]
            counts[mode] = len(phase["nodes"])
            if mode == "fused":
                gates = plan["silu_mul"]
                assert counts["plain"]-counts["fused"] == len(gates) > 0
        if args.baseline_worker:
            assert (root/"baseline.json").read_bytes() == (root/"candidate.json").read_bytes()
            assert counts["baseline"] == counts["candidate"]
        # Compare per-position distributions on identical inputs, outside timing.
        case = [(prompt[:1], prompt[1:]+[0], None)]
        a, b = [run(args.host, root/mode, case, trace=True)[0] for mode in modes]
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        for mode in modes:
            sessions[mode] = session(stack, args.host, root/mode)
        expected, timings, samples = paired_timings(sessions, prompt)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(json.dumps(dict(**graph.identity(), hardware=torch.cuda.get_device_name(),
                          worker_sha256=hashlib.sha256(args.worker.read_bytes()).hexdigest(),
                          baseline_sha256=hashlib.sha256(workers[0].read_bytes()).hexdigest(),
                          plan_sha256=digest,
                          prompt=prompt, generated=expected, execution_nodes=counts,
                          aligned_logits=list(a.shape), max_absolute_error=float((a-b).abs().max()),
                          medians_ms=timings, samples=samples), indent=2))


if __name__ == "__main__":
    main()
