"""Exercise mixed quota recall and idle retirement on one real CUDA device."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from tests.harness.device_headroom import catalog
from tests.harness.package_checkpoints import measured_service
from tests.harness.service import call


LENDER = """
import torch

class State:
    def __init__(self, value):
        self.value = torch.tensor(value, device="cuda")
        self.ready = False

    def append(self, chunk):
        self.value += chunk["data"]
        self.ready = True

    def close(self):
        pass


class Model:
    def __init__(self, domain):
        self.domain = domain
        self.limit = 128
        self.buffer = torch.full((32 << 20,), 9, device="cuda", dtype=torch.uint8)

    def resident_pool_bytes(self):
        return {self.domain: {"quota": self.limit << 20,
                              "allocated": self.buffer.nbytes,
                              "revocable_mib": self.limit - 32}}

    def revoke_pool(self, domain, mib):
        assert domain == self.domain and 0 < mib <= self.limit - 32
        self.limit -= mib
        return mib

    def grow_cache(self, domain, mib):
        assert domain == self.domain and self.limit + mib <= 128
        self.limit += mib

    def open(self, task, data):
        return State(data)

    def step(self, state):
        if not state.ready:
            return {"phase": "await", "input_boundary": {"update": state.value.item()}}
        if self.limit < 128:
            return {"phase": "cache_wait", "telemetry": {
                "cache_wait_domain": self.domain, "cache_debt_target_mib": 0}}
        return {"phase": "finish", "output": (state.value + self.buffer[0]).item()}


def load_model(context):
    return Model(context["device"])
"""

PEER = """
import torch

def load_model(context):
    weights = torch.full((32 << 20,), 2, device="cuda", dtype=torch.uint8)
    return lambda task, x: (weights[-1] * x).item()
"""


def package(root, name, resident, source):
    folder = root / name
    folder.mkdir()
    target = dict(resident_mib={"$device": resident, "cpu:0": 1024},
                  session_mib={"$device": 1}, work_mib={"$device": 1})
    spec = dict(abi=1, model=name, tasks=[name], files=[], targets={"cuda": target})
    (folder / "muxrt_model.py").write_text("MUXRT_MODEL = " + repr(spec) + "\n" + source)
    return folder


def native_catalog(worker):
    uuid, = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).splitlines()
    device = "cuda:" + uuid
    env = {"CUDA_VISIBLE_DEVICES": uuid}
    queue = dict(provider="cuda", ready=True, device_class="gpu", pool_domain=device,
                 memory_domains=[device], worker_env=env, features=["cuda"])
    plans = [dict(id=name, model=name, tasks=[name], plugin="native", compute=[device],
                  resident_mib={device: mib}, session_mib={device: 1}, work_mib={device: 1},
                  options={"entry": str(worker)})
             for name, mib in (("idle", 512), ("held", 768), ("front", 640))]
    return dict(version=1, live_probe=True, devices={device: 0}, compute_devices={device: queue},
                plugins={"native": dict(program=str(worker), env=env)}, plans=plans)


def replay(binary, gap, worker=None):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        if worker:
            config = native_catalog(worker)
        else:
            config = catalog("--python", sys.executable, package(root, "idle", 512, PEER),
                             package(root, "held", 768, LENDER), package(root, "front", 640, PEER))
        device, = {p["compute"][0] for p in config["plans"]}
        # The active session costs 769 MiB. Cold admission costs 642 MiB.
        budget = 769 + 642 - gap
        config["devices"][device] = budget
        env = dict(os.environ, MUXRT_CACHE=str(root / "cache"))
        with measured_service(root, config, env, binary=binary) as (sock, digest):
            def submit(name, value):
                return call(sock, dict(id=name, task=name, input=value, trace=True,
                                       deadline_ms=60000), timeout=70)

            warm = submit("idle", 7)
            assert warm.get("ok") == 14, warm
            held = submit("held", 21)
            assert held.get("partial") == 21, held
            before = call(sock, {"resources": True})
            front = submit("front", 8)
            assert front.get("ok") == 16, front
            after = call(sock, {"resources": True})
            end = call(sock, {"append_input": "held",
                              "chunk": {"sequence": 0, "end": True, "data": 12}}, timeout=60)
            assert end.get("ok") == 42, end
            final = call(sock, {"resources": True})
            row = dict(host=digest, device=device, gap=gap, budget=budget,
                       before=before, after=after, final=final, front=front, end=end)
            if worker:
                row["native_worker"] = sha256(worker.read_bytes()).hexdigest()
            return row


def audit(row, expected):
    domain, gap = row["device"], row["gap"]
    if not domain.startswith("cuda:") or gap not in (0, 48) or row["budget"] != 1411 - gap:
        raise ValueError("unexpected device or workload")
    front, end = row["front"], row["end"]
    if (front["ok"], end["ok"]) != (16, 42):
        raise ValueError("changed CUDA result")
    if "native_worker" in row:
        if (len(row["native_worker"]) != 64 or end["trace"][-1]["resources"]["peak_bytes"] != 128 << 20):
            raise ValueError("native grant not exercised")
    plan = end["plan"]
    history = end["instance_lifecycle"]
    idle, = [v for k, v in history.items() if k.split("@", 1)[0] == "idle"]
    if idle["last_unload"]["released_reservation_mib"][domain] != 512:
        raise ValueError("idle reservation not retired")
    held = history[plan]
    if "last_unload" in held or "last_park" in held:
        raise ValueError("active instance was displaced")
    if expected:
        recall = held["last_pool_revocation"]
        grant = held["last_cache_grant"]
        if (recall["domain"] != domain or grant["domain"] != domain
                or recall["requested_mib"] != expected or recall["revoked_mib"] != expected
                or grant["granted_mib"] != expected or grant["remaining_debt_mib"] != 0):
            raise ValueError("incorrect loan settlement")
    elif "last_pool_revocation" in held or "last_cache_grant" in held:
        raise ValueError("unnecessary loan")

    for phase, loan, total in (("before", 0, 1281), ("after", expected, 1409 - expected),
                               ("final", 0, 768 if gap else 1408)):
        snapshot = row[phase]
        ledger = snapshot["domains"][domain]
        if (ledger["limit_mib"] != row["budget"] or ledger["reserved_mib"] != total
                or total > row["budget"] or ledger["observed_free_mib"] <= 0
                or ("native_worker" not in row and ledger["probe_provider"] != "cuda")):
            raise ValueError(f"inconsistent {phase} ledger")
        owners = snapshot["owners"]
        sessions = [r["request"] for r in owners if r["kind"] == "session"]
        if sessions != ([] if phase == "final" else ["held"]):
            raise ValueError(f"unexpected live sessions at {phase}")
        owner, = [r for r in owners if r["kind"] == "resident" and r["plan"] == plan]
        pool = owner["resident_pool_bytes"][domain]
        if (owner["reserved_mib"][domain] != 768 - loan or pool["quota"] != (128 - loan) << 20
                or pool["allocated"] != 32 << 20 or pool.get("revocable_mib", 0) != 96 - loan):
            raise ValueError(f"inconsistent {phase} pool")
    print(row["host"][:12], "gap MiB", gap, "recalled and restored MiB", expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hosts", nargs=2, type=Path, metavar=("BASE", "CANDIDATE"))
    parser.add_argument("--native-worker", type=Path, help="use a compiled native pool fixture")
    args = parser.parse_args()
    if args.native_worker and not args.hosts:
        parser.error("--native-worker requires --hosts")
    if args.hosts:
        worker = args.native_worker.resolve() if args.native_worker else None
        rows = [replay(binary.resolve(), gap, worker) for gap in (0, 48) for binary in args.hosts]
        args.output.write_text(json.dumps(rows, indent=2) + "\n")
    else:
        rows = json.loads(args.output.read_text())
    if ([row["gap"] for row in rows] != [0, 0, 48, 48]
            or len({row.get("native_worker") for row in rows}) != 1
            or len({row["device"] for row in rows}) != 1
            or len({row["host"] for row in rows}) != 2
            or [row["host"] for row in rows] != [rows[0]["host"], rows[1]["host"]] * 2):
        raise ValueError("need the same baseline and candidate on one device at both budgets")
    for row, expected in zip(rows, (96, 0, 96, 48), strict=True):
        audit(row, expected)
