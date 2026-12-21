"""Interrupt only a private test worker after two tasks own live sessions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import signal
from time import monotonic, sleep

from builders.graph.device import CudaDevice
from builders.graph.batch import sha
from .graph_group import call, serving
from .graph_service import memory


def interrupt(server, pid, worker_hash):
    # Pin the process before checking ownership. Never signal a recycled PID.
    fd = os.pidfd_open(pid)
    try:
        proc = Path(f"/proc/{pid}")
        if (server.poll() is not None or os.getpgid(pid) != server.pid
                or f"PPid:\t{server.pid}" not in (proc/"status").read_text().splitlines()
                or sha(proc/"exe") != worker_hash):
            raise RuntimeError("worker is not a direct child of this test service")
        signal.pidfd_send_signal(fd, signal.SIGKILL)
    finally:
        os.close(fd)


def wait(sock, condition):
    deadline = monotonic()+15
    while monotonic() < deadline:
        row, = call(sock, {"instances": True})["instances"].values()
        if condition(row):
            return row
        sleep(.002)
    raise TimeoutError(f"last state: {row['state']}, bound: {row['bound_sessions']}")


def snapshot(row):
    return {k: row[k] for k in ("state", "bound_sessions", "acknowledged_sessions", "recovery")}


def replay(host, group, length):
    device = CudaDevice(host)
    package = group/"package"
    path = package/"muxrt_model.json"
    tasks = json.loads(path.read_bytes())["tasks"]
    worker = sha(package/"worker")
    prompt = list(range(1024, 1024+length))

    def request(task, count=17):
        return dict(id=task, task=task, model="graph-group", trace=True,
                    input=dict(token_ids=prompt, max_new_tokens=count))

    with serving(host, group/"deploy.json") as (sock, server), ThreadPoolExecutor(2) as pool:
        def pair():
            replies = list(pool.map(lambda t: call(sock, request(t)), tasks))
            return {r["id"]: dict(ids=r["ok"]["token_ids"], turns=[s["turn"] for s in r["trace"]])
                    for r in replies}

        before = pair()
        initial = memory(device, server, 1)
        pending = [pool.submit(call, sock, request(task, 128)) for task in tasks]
        busy = wait(sock, lambda r: r["state"] == "busy" and r["acknowledged_sessions"] == 2)
        pid = busy["host_cpu"]["pid"]
        if pid not in initial:
            raise RuntimeError("unexpected worker before interruption")
        start = monotonic()
        interrupt(server, pid, worker)
        lost = [f.result(timeout=10) for f in pending]
        backoff = wait(sock, lambda r: r["state"] == "backoff")
        denied = [call(sock, request(t)) for t in tasks]
        released = memory(device, server, 0)
        idle = wait(sock, lambda r: r["recovery"] and r["recovery"]["retry_after_ms"] == 0)
        after = pair()
        ready = wait(sock, lambda r: r["state"] == "ready" and r["bound_sessions"] == 0)
        elapsed = (monotonic()-start)*1000
        final = memory(device, server, 1)
        replacement = ready["host_cpu"]["pid"]
        if replacement not in final or pid == replacement:
            raise RuntimeError("expected one replacement CUDA worker")
        failures = []
        for task, loss, rejection in zip(tasks, lost, denied, strict=True):
            match = re.fullmatch(r"instance (.+) in restart backoff; retry after ([0-9]+) ms",
                                 rejection.get("error", ""))
            if (not match or match[1] != loss.get("plan") or task != loss["id"] or task != rejection["id"]
                    or "ok" in loss or "ok" in rejection or loss.get("error_kind") != "worker_failure"
                    or "worker" not in loss["error"] or "timed out" in loss["error"]):
                raise ValueError("unexpected worker loss or retry response")
            failures.append(dict(task=task, kind=loss["error_kind"], retry_after_ms=int(match[2])))
        return dict(hardware=device.hardware, host_sha256=sha(host), worker_sha256=worker,
                    manifest_sha256=sha(path), tasks=tasks, token_start=1024, length=length,
                    before=before, after=after, recovery_ms=elapsed,
                    changed_worker=True, observed_mib=[initial[pid], sum(released.values()), final[replacement]],
                    states=list(map(snapshot, (busy, backoff, idle, ready))),
                    failures=failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("group", type=Path)
    parser.add_argument("--length", type=int, choices=(32, 64), required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.host, args.group, args.length), indent=2))
