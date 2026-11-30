"""An external stateful package lends quota at an input boundary and later borrows it back."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from tests.scheduler.device_headroom import catalog
from tests.runtime.package_checkpoints import serve
from tests.integration.service import call

DOMAIN = "cpu:0"
MIB = 1 << 20


def package(folder, name, resident, source, growth=0, files=()):
    dest = folder / name
    dest.mkdir()
    target = {
        "resident_mib": {DOMAIN: resident},
        "session_mib": {DOMAIN: 1},
        "work_mib": {DOMAIN: 1},
    }
    if growth:
        target["cache_growth_mib"] = {DOMAIN: growth}
    spec = {
        "abi": 1,
        "model": name,
        "tasks": [name],
        "files": list(files),
        "targets": {"linux-host": target},
    }
    (dest / "muxrt_model.py").write_text("MUXRT_MODEL = " + repr(spec) + "\n" + source)
    return dest


DONOR = """
class State:
    def __init__(self, value):
        self.value = value
        self.ready = False

    def append(self, chunk):
        self.value += chunk["data"]["add"]
        self.ready = True

    def close(self):
        pass


class Model:
    def __init__(self):
        self.limit = 16
        self.backing = bytearray(1048577)
        self.backing[0] = 9

    def resident_pool_bytes(self):
        return {"cpu:0": {"quota": self.limit << 20, "allocated": len(self.backing),
                          "revocable_mib": ((self.limit << 20) - len(self.backing)) >> 20}}

    def revoke_pool(self, domain, mib):
        assert domain == "cpu:0" and 0 < mib <= self.resident_pool_bytes()[domain]["revocable_mib"]
        self.limit -= mib
        return mib

    def grow_cache(self, domain, mib):
        assert domain == "cpu:0" and self.limit + mib <= 20
        self.limit += mib

    def open(self, task, data):
        return State(data["value"])

    def step_with_budget(self, state, budget_ms):
        result = self.step(state)
        result.setdefault("telemetry", {})["received_ms"] = budget_ms
        return result

    def step(self, state):
        if not state.ready:
            return {"phase":"await", "input_boundary":{"update": state.value}}
        if self.limit < 20:
            return {"phase":"cache_wait", "telemetry":{"cache_wait_domain":"cpu:0","cache_debt_target_mib":0}}
        return {"phase":"finish", "output": state.value + self.backing[0]}


def load_model(context):
    return Model()
"""


def run():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        donor = package(root, "aggregate", 32, DONOR, growth=4)
        peer = package(
            root,
            "score",
            18,
            "def load_model(context):\n    return lambda task, x: x * 2\n",
        )
        cat = catalog("--device", DOMAIN, "--python", sys.executable, donor, peer)
        # Active donor (32+1) plus cold peer (18+1+1) exceed the ledger by 14 MiB.
        cat["devices"][DOMAIN] = 39
        cat["step_slice_ms"] = 2
        with serve(root, cat, os.environ.copy()) as sock:
            initial = call(
                sock,
                {
                    "id": "held",
                    "task": "aggregate",
                    "trace": True,
                    "input": {"value": 21},
                },
            )
            assert initial["partial"] == 21
            scored = call(
                sock, {"id": "peer", "task": "score", "input": 7, "deadline_ms": 10000}
            )
            assert scored["ok"] == 14
            owners = call(sock, {"resources": True})["owners"]
            assert any(
                r["kind"] == "session" and r["request"] == "held" for r in owners
            )
            row = next(
                r
                for r in owners
                if r["kind"] == "resident" and r["plan"].startswith("aggregate@")
            )
            pool = row["resident_pool_bytes"][DOMAIN]
            assert row["reserved_mib"][DOMAIN] == 18 and pool["quota"] == 2 * MIB
            assert pool["allocated"] == MIB + 1 and pool.get("revocable_mib", 0) == 0
            end = call(
                sock,
                {
                    "append_input": "held",
                    "chunk": {"sequence": 0, "end": True, "data": {"add": 12}},
                },
            )
            assert end["ok"] == 42
            assert end["trace"][-1]["resources"]["received_ms"] == 2
            history = end["instance_lifecycle"][row["plan"]]
            assert history["last_pool_revocation"]["revoked_mib"] == 14
            assert history["last_cache_grant"]["granted_mib"] == 18
            assert history["last_cache_grant"]["remaining_debt_mib"] == 0
            assert "last_unload" not in history and "last_park" not in history
            return {
                "domain": DOMAIN,
                "configured_budget_mib": 39,
                "donor_after_revocation": row,
                "held_output": end["ok"],
                "peer_output": scored["ok"],
                "revocation": history["last_pool_revocation"],
                "regrowth": history["last_cache_grant"],
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n")
