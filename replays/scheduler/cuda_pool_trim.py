"""Verify native CUDA trim receipts against the resident worker's own GPU usage."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile

from replays.scheduler.cuda_pool_retirement import native_catalog
from tests.harness.package_checkpoints import measured_service
from tests.harness.service import call

# (idle 32 MiB blocks, admission deficit in MiB)
CASES = [(3, 64), (2, 64), (3, 33), (3, 96)]


def process_mib(device, pid):
    listing = subprocess.check_output([
        "nvidia-smi", "-i", device.removeprefix("cuda:"),
        "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"
    ], text=True, timeout=10)
    values = [int(mib) for ident, mib in (line.split(",") for line in listing.splitlines())
              if int(ident) == pid]
    if len(values) != 1:
        raise RuntimeError(f"missing or ambiguous GPU accounting for worker {pid}")
    return values[0]


def replay(host, worker, blocks, gap):
    config = native_catalog(worker)
    config["plans"] = [p for p in config["plans"] if p["model"] != "idle"]
    held, = [p for p in config["plans"] if p["model"] == "held"]
    held["options"]["warm_blocks"] = blocks
    device, = config["devices"]
    config["devices"][device] = 769 + 642 - gap
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        env = dict(os.environ, MUXRT_CACHE=str(root / "cache"))
        with measured_service(root, config, env, binary=host) as (sock, digest):
            def submit(task, value):
                return call(sock, dict(id=task, task=task, input=value, trace=True,
                                       deadline_ms=30000), timeout=40)

            initial = submit("held", 21)["partial"]
            pid = initial["pid"]

            def snapshot():
                state = call(sock, {"resources": True})
                resident, = [o for o in state["owners"]
                             if o["kind"] == "resident" and o["plan"] == "held"]
                return dict(pid=pid, process_mib=process_mib(device, pid), ledger=state["domains"][device],
                            resident=resident, sessions=[o["request"] for o in state["owners"]
                                                        if o["kind"] == "session"])

            before = snapshot()
            front = submit("front", 8)
            after = snapshot()
            end = call(sock, dict(append_input="held", chunk=dict(sequence=0, end=True, data=12)),
                       timeout=40)
            return dict(host=digest, worker=sha256(worker.read_bytes()).hexdigest(),
                        device=device, blocks=blocks, gap=gap, initial=initial, front=front,
                        end=end, before=before, after=after, final=snapshot())


def verify(row):
    device, blocks, gap = row["device"], row["blocks"], row["gap"]
    initial = 32 + blocks * 32
    loan = 128 - initial
    physical = ((gap - loan + 31) // 32) * 32
    debt = physical + loan
    front, end = row["front"], row["end"]
    if (front["plan"] != "front" or end["plan"] != "held"
            or (row["initial"]["value"], front["ok"], end["ok"]) != (21, 16, 42)):
        raise ValueError("invalid continuation")
    history = end["instance_lifecycle"]["held"]
    if "last_park" in history or "last_unload" in history:
        raise ValueError("held worker was displaced")
    trim = history["last_memory_trim"]
    report = trim["report"]
    grant = history["last_cache_grant"]
    if (report["resident_pool_bytes"][device]["allocated"] != (initial - physical) << 20
            or report["resident_pool_bytes"][device]["quota"] != (128 - debt) << 20
            or trim != front["instance_lifecycle"]["held"]["last_memory_trim"]
            or history.get("last_pool_revocation", {}).get("revoked_mib", 0) != loan
            or trim["domain"] != device or trim["requested_mib"] != gap - loan
            or trim["confirmed_mib"] != physical or report["released_mib"] != physical
            or report["cache_released_mib"] != physical
            or report["reclaimable_mib"][device] != initial - 32 - physical
            or grant["domain"] != device or grant["granted_mib"] != debt
            or grant["remaining_debt_mib"] != 0):
        raise ValueError("invalid trim or repayment")
    for stage, quota, allocated, total in (
            ("before", 128, initial, 769), ("after", 128 - debt, initial - physical, 1409 - debt),
            ("final", 128, 128, 768)):
        sample = row[stage]
        pool = sample["resident"]["resident_pool_bytes"][device]
        ledger = sample["ledger"]
        if (sample["pid"] != row["initial"]["pid"] or sample["resident"]["plan"] != "held"
                or pool.get("cache_reclaimable_mib", 0) != allocated - 32
                or ledger["limit_mib"] != 1411 - gap or ledger["reserved_mib"] != total
                or sample["sessions"] != ([] if stage == "final" else ["held"])
                or sample["resident"]["reserved_mib"][device] != 640 + quota
                or pool["quota"] != quota << 20 or pool["allocated"] != allocated << 20
                or pool.get("revocable_mib", 0) != quota - allocated):
            raise ValueError(f"incorrect pool or ledger at {stage}")
    usage = [row[phase]["process_mib"] for phase in ("before", "after", "final")]
    if usage[0] - usage[1] != physical or usage[2] - usage[1] != debt:
        raise ValueError("GPU driver measurements contradict physical release or restoration")
    print("gap", gap, "loan", loan, "trim", physical, "grant", debt, "worker MiB", usage)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run", type=Path, nargs=2, metavar=("HOST", "WORKER"))
    args = parser.parse_args()
    if args.run:
        host, worker = (path.resolve() for path in args.run)
        rows = [replay(host, worker, blocks, gap) for blocks, gap in CASES]
        args.output.write_text(json.dumps(rows, indent=2) + "\n")
    else:
        rows = json.loads(args.output.read_text())
    if ([(r["blocks"], r["gap"]) for r in rows] != CASES
            or len({(r["device"], r["host"], r["worker"]) for r in rows}) != 1):
        raise ValueError("incomplete panel or changed deployment")
    for row in rows:
        verify(row)
