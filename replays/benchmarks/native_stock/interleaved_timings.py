"""Replay alternating BF16 prompt lengths through fresh native service processes."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import struct
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from client_burst import memory_samples

TABLES = {
    "muxrt-kernel-v1/64/4/6/bf16-panel-v3/": ("panel", 64, 6),
    "muxrt-kernel-v1/64/4/3/bf16-short-v5/": ("direct", 64, 3),
    "muxrt-kernel-v1/128/4/3/bf16-short-v6/": ("direct", 128, 3),
}
LENGTHS = (263, 320)
WARM = 16
ROUNDS = 48
BUDGETS = {"prefill-attention-23": 4705, "prefill-attention-7": 4193}


def requests(model, seed):
    rng = random.Random(seed)
    return [(n, json.dumps(dict(id=str(i), model=model, task="generate",
                               input=dict(input_ids=rng.choices(range(10, 16000), k=n),
                                          max_new_tokens=1))).encode()+b"\n")
            for i, n in enumerate(LENGTHS*(WARM+ROUNDS))]


def unpack(data, variants):
    # Fixed little-endian v1 table. Keep the GPU UUID out of shared reports.
    checksum = 14695981039346656037
    for byte in data[8:]:
        checksum = ((checksum ^ byte) * 1099511628211) % (1 << 64)
    if checksum != int.from_bytes(data[:8], "little"):
        raise ValueError("invalid timing checksum")
    layout = struct.Struct(f"<{variants}fII")
    buckets, = [count for tag, (_, count, size) in TABLES.items()
                if size == variants and data[8:].startswith(tag.encode())]
    boundary = len(data)-buckets*4*layout.size
    if boundary <= 8:
        raise ValueError("truncated timing table")
    tag, metadata = data[8:boundary].decode().split("/[", 1)
    worker, gpu, device, shape = json.loads("["+metadata)
    return dict(tag=tag, worker=worker, gpu_hash=sha256(gpu.encode()).hexdigest(),
                device=device, shape=shape, timings=list(layout.iter_unpack(data[boundary:])))


def launch(host, catalog, cache, panel, budget):
    env = dict(os.environ, MUXRT_CACHE=str(cache))
    run = dict(start=perf_counter_ns(), rows=[])
    with subprocess.Popen([host, "run", catalog], env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, start_new_session=True) as proc:
        try:
            with memory_samples(proc, run, budget):
                for n, packet in panel:
                    start = perf_counter_ns()
                    proc.stdin.write(packet)
                    proc.stdin.flush()
                    line = proc.stdout.readline()
                    elapsed = perf_counter_ns()-start
                    reply = json.loads(line)
                    if reply["id"] != str(len(run["rows"])) or "error" in reply:
                        raise ValueError(reply)
                    token, = reply["ok"]["token_ids"]
                    run["rows"].append([n, token, elapsed, reply["work_ms"]])
                proc.stdin.write(b'{"instances":true}\n')
                proc.stdin.flush()
                row, = json.loads(proc.stdout.readline())["instances"].values()
                info = row["load_report"]
                run.update(device=info["cuda_device"], restored=info["kernel_timings_restored"],
                           used=info["fixed_memory"]["receipt"]["used_bytes"])
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("native service failed")
    run["end"] = perf_counter_ns()
    return run


def measure(host, catalog, old, output, seed):
    config = json.loads(catalog.read_text())
    plan, = config["plans"]
    budget = BUDGETS[plan["options"]["muxrt_resident_layout"]]
    queue, = plan["compute"]
    domain = config["compute_devices"][queue]["pool_domain"]
    if plan["resident_mib"][domain]+plan["work_mib"][domain] != budget:
        raise ValueError("unexpected budget")
    if plan["options"]["bf16_reduction"] != "full":
        raise ValueError("full BF16 reduction required")
    release = plan["release"]
    panel = requests(plan["model"], seed)
    workers = [old.resolve(), Path(release["worker"]["source"])]
    hashes = [sha256(w.read_bytes()).hexdigest() for w in workers]
    if hashes[0] == hashes[1] or hashes[1] != release["worker"]["sha256"]:
        raise ValueError("expected different workers and a verified candidate")
    report = dict(seed=seed, model=plan["model"], workers=hashes, host=sha256(host.read_bytes()).hexdigest(),
                  files={k:v["sha256"] for k,v in release.items() if k!="worker"},
                  options=plan["options"], packets=sha256(b"".join(x for _,x in panel)).hexdigest(), runs=[])
    for arm in (0, 1, 1, 0):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"catalog.json"
            release["worker"].update(source=str(workers[arm]), sha256=hashes[arm])
            path.write_text(json.dumps(config))
            run = launch(host, path, root, panel, budget)
            run["arm"] = arm
            for f in (root/"kernel-timings").glob("*.bin"):
                data = f.read_bytes()
                for prefix, (key, _, variants) in TABLES.items():
                    if data[8:].startswith(prefix.encode()):
                        if key in run:
                            raise ValueError("duplicate timing table")
                        run[key] = unpack(data, variants)
            report["runs"].append(run)
            print(arm, run["gpu_memory"], flush=True)
    output.write_text(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("host", "catalog", "old", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--seed", type=int, default=20261227)
    measure(**vars(parser.parse_args()))
