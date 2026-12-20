"""Time identical requests on warm native SDK processes with one frozen worker."""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import random
import statistics
import subprocess
import tempfile
import time

from denoise_plan import prepare


@contextlib.contextmanager
def client(sdk, deployment, env, plan):
    with subprocess.Popen([sdk, deployment, plan, "--reuse"], env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            yield proc
        finally:
            proc.stdin.close()
            proc.wait(timeout=30)
            if proc.returncode:
                raise RuntimeError("SDK failed")


def benchmark(host, checkpoint, packages, rounds, steps, seed):
    if rounds < 2 or not 1 <= steps <= 50 or len(packages) < 2:
        raise ValueError("need at least two packages and rounds, and 1..50 steps")
    worker = (packages[0]/"worker").read_bytes()
    gpus = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap",
                                     "--format=csv,noheader"], text=True).splitlines()
    if len(gpus) != 1:
        raise ValueError("expected one visible NVIDIA device")
    clients, variants, hashes = [], [], []
    graph = None
    with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
        for i, package in enumerate(packages):
            if (package/"worker").read_bytes() != worker:
                raise ValueError("different binaries")
            descriptor = json.loads((package/"plugin.json").read_bytes())
            for node in descriptor["denoiser"]["nodes"]:
                node.pop("implementation", None)
            if graph is not None and descriptor != graph:
                raise ValueError("different logical graphs")
            graph = descriptor
            info, _, deployment, env, plan = prepare(host, checkpoint.resolve(), package, Path(tmp)/str(i))
            if not i:
                files = {key: hashlib.sha256((checkpoint/key).read_bytes()).hexdigest() for key in info["files"]}
            env.pop("MUXRT_MEASURE_WORKER_STEPS", None)
            proc = stack.enter_context(client(host.parent/"examples"/"stream_input", deployment, env, plan))
            clients.append(proc)
            target = info["target"]
            nodes = target["execution_plan"]["tasks"]["diffuse"]["phases"]["denoise"]["nodes"]
            name = package.parent.name if package.name == "package" else package.name
            variants.append(dict(name=name, session_mib=target["session_mib"]["$device"],
                                 implicit=sum(n["op"].startswith("conv3x3.") for n in nodes),
                                 descriptor_sha256=hashlib.sha256((package/"plugin.json").read_bytes()).hexdigest(),
                                 request_ms=[]))
        rng = random.Random(831)
        orders = []
        for r in range(-2, rounds):
            order = list(range(len(clients)))
            rng.shuffle(order)
            if r >= 0:
                orders.append(order)
            data = (json.dumps(dict(id=str(r), model="ddpm", task="diffuse",
                                    input=dict(steps=steps, seed=seed+r)))+"\n").encode()
            ref = None
            for i in order:
                proc = clients[i]
                start = time.perf_counter_ns()
                proc.stdin.write(data)
                proc.stdin.flush()
                reply = proc.stdout.readline()
                elapsed = (time.perf_counter_ns()-start)/1e6
                rgb = bytes(json.loads(reply)["ok"]["rgb"])
                if len(rgb) != 3072 or (ref is not None and rgb != ref):
                    raise ValueError(f"output mismatch for {packages[i]} round {r}")
                ref = rgb
                if r >= 0:
                    variants[i]["request_ms"].append(elapsed)
            if r >= 0:
                hashes.append(hashlib.sha256(ref).hexdigest())
    for variant in variants:
        variant["median_ms"] = statistics.median(variant["request_ms"])
    return dict(hardware=gpus[0], files=files, seed=seed, rgb_sha256=hashes,
                sdk_sha256=hashlib.sha256((host.parent/"examples"/"stream_input").read_bytes()).hexdigest(),
                worker_sha256=hashlib.sha256(worker).hexdigest(), steps=steps, orders=orders,
                variants=variants)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("packages", nargs="+", type=Path)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=12)
    print(json.dumps(benchmark(**vars(parser.parse_args())), indent=2))
