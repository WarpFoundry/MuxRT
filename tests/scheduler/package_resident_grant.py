"""A one-call model can lend and reacquire an optional lookup table across requests."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from tests.scheduler.deadline_outcomes import wait_for
from tests.scheduler.device_headroom import catalog
from tests.runtime.package_checkpoints import serve
from tests.scheduler.package_pool_lending import DOMAIN, MIB, package
from tests.integration.service import call

MODEL = """
import mmap
from pathlib import Path
import os
import time

class Lookup:
    def __init__(self, scale):
        self.attempts = 0
        self.scale = scale
        self.mapping = self.build()

    def build(self):
        data = mmap.mmap(-1, 8 << 20)
        for offset in range(0, len(data), mmap.PAGESIZE):
            data[offset] = (offset // mmap.PAGESIZE % 8) * self.scale
        return data

    def __call__(self, task, x):
        value = self.mapping[x * mmap.PAGESIZE] if self.mapping else (x % 8) * self.scale
        return {"value": value, "used_mapping": self.mapping is not None}

    def resident_pool_bytes(self):
        size = len(self.mapping) if self.mapping else 0
        return {"cpu:0": {"quota": size, "allocated": size}}

    def resident_demand(self):
        if self.mapping:
            return {"reclaimable_mib": {"cpu:0": 8}}
        return {"optional_resident_object":{"domain":"cpu:0", "object":"buckets", "setup_ms":3},
                "reclaimable_mib":{"cpu:0":0}}

    def trim_memory(self, domain, mib, *, keep_page_quota):
        assert domain == "cpu:0" and 0 < mib <= 8
        self.mapping.close()
        self.mapping = None
        return {"released_mib":8, "released_objects_mib":{"buckets":8}}

    def renew_resident(self, domain, object_id, mib):
        assert self.mapping is None and (domain,object_id,mib) == ("cpu:0","buckets",8)
        self.attempts += 1
        if self.attempts == 2:
            marker = Path(os.environ["MUXRT_TEST_RENEW_BARRIER"])
            marker.touch()
            until = time.monotonic() + 5
            while not marker.with_suffix(".release").exists():
                assert time.monotonic() < until
                time.sleep(0.001)
        if self.attempts <= 2:
            return False
        self.mapping = self.build()

def load_model(context):
    return Lookup(int((context["root"] / "scale").read_text()))
"""


def run():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        donor = package(root, "lookup", 32, MODEL, files=["scale"])
        (donor / "scale").write_text("7")
        peer = package(
            root,
            "peer",
            10,
            "def load_model(context):\n    return lambda task, x: x * 2\n",
        )
        cat = catalog("--device", DOMAIN, "--python", sys.executable, donor, peer)
        cat["devices"][DOMAIN] = 63
        cat["step_slice_ms"] = 2
        next(p for p in cat["plans"] if p["model"] == "peer")["work_mib"][DOMAIN] = 24
        marker = root / "entered"
        env = dict(
            os.environ,
            MUXRT_TEST_RENEW_BARRIER=str(marker),
            MUXRT_LOG_DIR=str(root),
            MUXRT_LOG_LEVEL="debug",
            MUXRT_LOG_SAMPLE_EVERY="1",
        )
        with serve(root, cat, env) as sock:

            def lookup(ident):
                return call(sock, dict(id=ident, task="lookup", input=3, trace=True))

            def owner():
                return next(
                    r
                    for r in call(sock, {"resources": True})["owners"]
                    if r["kind"] == "resident" and r["plan"] == before["plan"]
                )

            before = lookup("initial")
            assert before["ok"] == {"value": 21, "used_mapping": True}
            other = call(sock, dict(id="other", task="peer", input=11))
            assert other["ok"] == 22
            lent = owner()
            assert lent["reserved_mib"][DOMAIN] == 24 and lent["released_objects_mib"][
                DOMAIN
            ] == {"buckets": 8}
            eager = lookup("recompute")
            assert eager["ok"] == {"value": 21, "used_mapping": False}
            declined = lookup("declined")
            assert (
                declined["ok"] == eager["ok"] and owner()["reserved_mib"][DOMAIN] == 24
            )
            with ThreadPoolExecutor(1) as pool:
                client = pool.submit(lookup, "cancel-at-grant")
                until = time.monotonic() + 5
                while not marker.exists():
                    assert not client.done() and time.monotonic() < until
                    time.sleep(0.001)
                assert call(sock, {"cancel": "cancel-at-grant"})["cancel_requested"]
                marker.with_suffix(".release").touch()
                cancelled = client.result()
            assert cancelled["error_kind"] == "cancelled"
            assert lookup("new-demand")["ok"] == eager["ok"]
            after = lookup("restored")
            assert after["ok"] == before["ok"]
            ready = owner()
            assert (
                ready["reserved_mib"][DOMAIN] == 32
                and "released_objects_mib" not in ready
            )
            assert ready["resident_pool_bytes"][DOMAIN]["allocated"] == 8 * MIB
            history = after["instance_lifecycle"][before["plan"]]
            assert (
                "last_unload" not in history
                and history["last_resident_grant"]["object"] == "buckets"
            )

            def restored_tick():
                for line in (root / "muxrt.jsonl").read_text().splitlines():
                    if not line.endswith("}"):
                        continue
                    row = json.loads(line)
                    fields = row["fields"]
                    if (
                        row["event"] == "worker_command"
                        and fields.get("op") == "tick"
                        and fields.get("request_id") == "restored"
                    ):
                        return fields

            tick = wait_for(restored_tick, bool)
            assert tick.get("budget_ms") == 2, tick
            return dict(
                renewed_tick_budget_ms=tick["budget_ms"],
                lent=lent,
                restored=ready,
                original=before["ok"],
                eager=eager["ok"],
                after=after["ok"],
                peer=other["ok"],
                declined=history["last_resident_decline"],
                cancelled=cancelled["error_kind"],
                grant=history["last_resident_grant"],
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n")
