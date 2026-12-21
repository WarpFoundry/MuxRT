"""Linux single-GPU qualification driver for isolated process pairs."""
import ctypes as ct
import json
import math
import tempfile
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter, sleep

INTERVAL = .02


class Process(ct.Structure):
    _fields_ = [("pid", ct.c_uint), ("bytes", ct.c_ulonglong),
                ("gpu_instance", ct.c_uint), ("compute_instance", ct.c_uint)]


def checked(code):
    if code:
        raise RuntimeError(f"NVML error {code}")


class Monitor:
    def __init__(self):
        self.nv = ct.CDLL("libnvidia-ml.so.1")
        checked(self.nv.nvmlInit_v2())
        self.handle = ct.c_void_p()
        checked(self.nv.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(self.handle)))

    def sample(self, pgid):
        rows = (Process * 128)()
        count = ct.c_uint(len(rows))
        checked(self.nv.nvmlDeviceGetComputeRunningProcesses_v3(
            self.handle, ct.byref(count), rows))
        total = 0
        for proc in rows[:count.value]:
            try:
                if os.getpgid(proc.pid) == pgid:
                    total += proc.bytes
            except ProcessLookupError:
                pass
        return total


def measure(call):
    output = call()
    ready = perf_counter()
    call()
    samples = []
    for _ in range(3):
        start = perf_counter()
        got = call()
        samples.append(perf_counter() - start)
        if got != output:
            raise ValueError("resident result changed")
    return dict(first_at=ready, resident_s=samples, median_s=median(samples)), output


def summarize(baseline, records):
    """Recompute resident performance from five alternating process pairs."""
    engines = ("native", baseline)
    if baseline == "native" or len(records) != 10:
        raise ValueError("need two engines and five pairs")
    rows = {name: [] for name in engines}

    def positive(value):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("invalid benchmark sample")
        return value

    for index, record in enumerate(records):
        pair, position = divmod(index, 2)
        engine = engines[(pair+position) % 2]
        if (record["pair"], record["position"], record["engine"]) != (pair+1, position+1, engine):
            raise ValueError("incorrect launch order")
        if len(record["resident_s"]) != 3:
            raise ValueError("expected three resident requests")
        elapsed = median(positive(x) for x in record["resident_s"])
        rows[engine].append(dict(median_s=elapsed, cold_s=positive(record["cold_s"]),
                                 peak_mib=positive(record["peak_mib"]),
                                 units_s=positive(record.get("units", 1))/elapsed))
    stats = {e: {key: median(r[key] for r in runs) for key in runs[0]} for e, runs in rows.items()}
    native, reference = stats["native"], stats[baseline]
    stats["improvement"] = 1 - native["median_s"]/reference["median_s"]
    stats["parity"] = dict(resident=native["median_s"] <= reference["median_s"],
                           throughput=native["units_s"] >= reference["units_s"],
                           peak_mib=native["peak_mib"] <= reference["peak_mib"])
    return stats


def run_pair_series(baseline, results, command, metadata):
    with tempfile.TemporaryDirectory(prefix="muxrt-pairs-") as cache:
        return _run_pairs(baseline, results, command, metadata, cache)


def _run_pairs(baseline, results, command, metadata, cache):
    monitor = Monitor()
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version",
                                   "--format=csv,noheader"], text=True).strip()
    results.mkdir(parents=True, exist_ok=True)
    info = dict(gpu=gpu, poll_interval_s=INTERVAL, **metadata)
    (results/"environment.json").write_text(json.dumps(info, indent=2)+"\n")
    records = []
    for pair in range(5):
        order = ["native", baseline]
        if pair % 2:
            order.reverse()
        for position, engine in enumerate(order):
            name = f"{pair+1}-{engine}"
            dest = results/(name+".json")
            log = results/(name+".log")
            with log.open("w") as f:
                args = command(engine, dest)
                start = perf_counter()
                with subprocess.Popen(args, start_new_session=True, stdout=f, stderr=f,
                                      env=dict(os.environ, MUXRT_CACHE=cache)) as p:
                    peak = 0
                    while p.poll() is None:
                        peak = max(peak, monitor.sample(p.pid))
                        sleep(INTERVAL)
                    if p.returncode or not peak:
                        raise RuntimeError(f"{name} failed, see {log}")
            row = json.loads(dest.read_text())
            row.update(engine=engine, pair=pair+1, position=position+1,
                       cold_s=row.pop("first_at")-start, peak_mib=peak/2**20)
            row["units_s"] = row.get("units", 1) / row["median_s"]
            dest.write_text(json.dumps(row, indent=2)+"\n")
            records.append(row)
            print(name, round(row["cold_s"], 3), round(row["median_s"], 4), row["peak_mib"],
                  flush=True)
    stats = summarize(baseline, records)
    (results/"summary.json").write_text(json.dumps(stats, indent=2)+"\n")
    print(stats)


def sdk_client():
    return Path(os.environ.get("CARGO_TARGET_DIR", "target"))/"release/examples/stream_input"


def native_session(binary, model, root, *, reuse_cache=False):
    os.environ.pop("MUXRT_MODEL_PLUGINS", None)
    deploy = root/"installed"
    subprocess.run([binary, "import", model, deploy], check=True)
    raw = subprocess.check_output([binary, "resolve", deploy/"deploy.json"])
    plan, = json.loads(raw)["plans"]
    cache = Path(os.environ["MUXRT_CACHE"]) if reuse_cache and "MUXRT_CACHE" in os.environ else None
    if cache is None:
        catalog = root/"catalog.json"
        catalog.write_bytes(raw)
    else:
        # The SDK takes its local object cache relative to the catalog.
        # Use the same warm cache as the CLI, and a private catalog file.
        cache.mkdir(parents=True, exist_ok=True)
        catalog = cache/(root.name+"-catalog.json")
        with catalog.open("xb") as f:
            f.write(raw)
    worker = subprocess.Popen([sdk_client(), catalog, plan["id"], "--reuse"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    if reuse_cache:
        worker.private_catalog = catalog
    return worker


def request(worker, model, task, data):
    job = dict(id="sample", model=model.name, task=task, input=data)
    print(json.dumps(job), file=worker.stdin, flush=True)
    return json.loads(worker.stdout.readline())["ok"]
