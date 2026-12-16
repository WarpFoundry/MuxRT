"""Check native pool commands, allocation bounds and session survival on CUDA."""
from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess


def run(worker, fixed, cached=False):
    domain = "cuda:0"
    plan = dict(model="held", compute=[domain], options={"entry": "worker"})
    if cached:
        plan["options"]["warm_blocks"] = 3
    if fixed:
        plan["fixed_memory"] = {"outside_pool_mib": 64}
    with subprocess.Popen([worker], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        def call(op, *, reject=False, **fields):
            proc.stdin.write(json.dumps(dict(op=op, **fields)) + "\n")
            proc.stdin.flush()
            result = json.loads(proc.stdout.readline())
            if reject:
                assert "error" in result, result
                return
            return result["ok"]

        try:
            load = call("load", plan=plan)
            if fixed:
                for op in ("grow_cache", "revoke_pool", "trim_memory"):
                    call(op, domain=domain, mib=1, reject=True)
                return
            if cached:
                assert load["reclaimable_mib"][domain] == 96
                assert call("revoke_pool", domain=domain, mib=96)["revoked_mib"] == 0
                protected = call("trim_memory", domain=domain, mib=96, keep_page_quota=True)
                assert protected["released_mib"] == 0 and protected["reclaimable_mib"][domain] == 96
                # Complete blocks are indivisible. A 33 MiB deficit needs two blocks.
                trim = call("trim_memory", domain=domain, mib=33)
                assert trim["released_mib"] == trim["cache_released_mib"] == 64
                assert trim["reclaimable_mib"][domain] == 32
                assert trim["resident_pool_bytes"][domain]["allocated"] == 64 << 20
                assert call("trim_memory", domain=domain, mib=128)["released_mib"] == 32
                empty = call("trim_memory", domain=domain, mib=1)
                assert empty["released_mib"] == empty["reclaimable_mib"][domain] == 0
                assert empty["resident_pool_bytes"][domain]["quota"] == 32 << 20
                return
            assert load["resident_pool_bytes"][domain]["revocable_mib"] == 96
            call("open", request=dict(id="session", task="held", input=21))
            assert call("tick", id="session")["input_boundary"]["update"] == 21
            for op in ("grow_cache", "revoke_pool", "trim_memory"):
                for invalid in (0, -1, 0.5, "8", True):
                    call(op, domain=domain, mib=invalid, reject=True)
                call(op, domain="cuda:1", mib=1, reject=True)
            recall = call("revoke_pool", domain=domain, mib=128)
            assert recall["revoked_mib"] == 96
            assert recall["resident_pool_bytes"][domain] == dict(
                allocated=32 << 20, quota=32 << 20, revocable_mib=0)
            assert call("revoke_pool", domain=domain, mib=1)["revoked_mib"] == 0
            call("input", id="session", chunk=dict(sequence=0, end=True, data=12))
            assert call("tick", id="session")["phase"] == "cache_wait"
            for excess in (97, 2**64 - 1):
                call("grow_cache", domain=domain, mib=excess, reject=True)
            partial = call("grow_cache", domain=domain, mib=32)
            assert partial["resident_pool_bytes"][domain]["quota"] == 64 << 20
            assert call("tick", id="session")["phase"] == "cache_wait"
            assert call("grow_cache", domain=domain, mib=64)["granted_mib"] == 64
            end = call("tick", id="session")
            assert end["output"] == 42 and end["telemetry"]["peak_bytes"] == 128 << 20
            assert end["telemetry"]["resident_pool_bytes"] == load["resident_pool_bytes"]
        finally:
            call("unload")
            proc.stdin.close()
            assert proc.wait(timeout=10) == 0


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    args = parser.parse_args()
    for mode in (False, True):
        run(args.worker.resolve(), mode)
    run(args.worker.resolve(), False, cached=True)
