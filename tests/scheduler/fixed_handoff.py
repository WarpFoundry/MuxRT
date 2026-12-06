"""Vary sampled CUDA headroom while an urgent request waits on a fixed instance."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import time

from tests.integration.service import call
from tests.runtime.delayed_worker_reply import wait_file
from tests.runtime.package_checkpoints import measured_service
from tests.scheduler.device_headroom import set_control, wait_domain


def replay(binary, worker, device, *, expect_early=False, hold_low=False):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        peak = 1024
        capacity = 3 * peak
        control = root / "free.json"
        set_control(control, json.dumps({device: capacity}))
        # Only the headroom sample is controlled. Both workers execute on CUDA
        # and back their grants using the same allocator as the product path.
        script = Path(__file__).with_name("replica_yield.py").resolve()
        config = dict(version=1, devices={device: capacity}, live_probe=True, gpu_reserve_mib=0,
                      plugins={"counter": dict(program=str(worker), args=[str(script), "--worker"])},
                      memory_probes={"controlled": dict(domains=[device], command=dict(
                          program="/bin/cat", args=[str(control)]))},
                      plans=[dict(id=name, model=name, plugin="counter", tasks=["scale"], compute=[device],
                                  resident_mib={device: peak}, work_mib={}, session_mib={}, max_sessions=1,
                                  fixed_memory={"outside_pool_mib": 128}) for name in ("active", "cold")])
        active, cold = "active", "cold"
        env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="backend:cudaMallocAsync",
                   MUXRT_COOPERATIVE_YIELD="1", MUXRT_POLICY="interactive",
                   MUXRT_CACHE=str(root / "cache"))
        with measured_service(root, config, env, binary=binary) as (sock, digest), ThreadPoolExecutor(1) as pool:
            def job(ident, plan, value, **options):
                return dict(id=ident, plan=plan, task="scale", input=dict(steps=value, **options), trace=True)

            assert call(sock, job("warm", active, 2))["ok"]["value"] == 2
            running = pool.submit(call, sock, job("busy", active, 3, gate=True, record_hint=True))
            try:
                wait_file(root / "boundary", 20)
                page = Path((root / "page").read_text())
                assert page.read_bytes() == bytes([0])
                set_control(control, json.dumps({device: peak - 1}))
                wait_domain(sock, device, lambda row: row["grantable_mib"] == peak - 1)
                with socket.socket(socket.AF_UNIX) as client:
                    client.settimeout(40)
                    client.connect(str(sock))
                    client.sendall((json.dumps({"submit": dict(job("urgent", cold, 5), priority=8)}) + "\n").encode())
                    with client.makefile("rb") as replies:
                        assert json.loads(replies.readline())["accepted"]
                        # The resource query runs after notification for the accepted request.
                        call(sock, {"resources": True})
                        early = bool(page.read_bytes()[0])
                        assert early == expect_early, early
                        if hold_low:
                            (root / "admitted").touch()
                            background = running.result(timeout=10)
                            assert background["ok"]["turns"] == ([1, 2] if expect_early else [3])
                        else:
                            set_control(control, json.dumps({device: peak}))
                            deadline = time.monotonic() + 12
                            while not page.read_bytes()[0]:
                                assert time.monotonic() < deadline, "no handoff after the new sample"
                                time.sleep(.003)
                        # The hint promises no grant. The launcher also protects
                        # any unbacked part of the live worker's lifetime grant.
                        set_control(control, json.dumps({device: 2 * peak}))
                        wait_domain(sock, device, lambda row: row["observed_free_mib"] == 2 * peak)
                        (root / "admitted").touch()
                        urgent = json.loads(replies.readline())
            finally:
                (root / "admitted").touch()
            background = running.result()
            assert urgent.get("ok", {}).get("value") == 5 and background.get("ok", {}).get("value") == 3, (urgent, background)
            dispatch = urgent["trace"][0]["dispatch_us"]
            if hold_low:
                assert background["trace"][-1]["finish_us"] <= dispatch
            else:
                first, last = background["trace"]
                assert first["finish_us"] <= dispatch < last["dispatch_us"]
            instances = call(sock, {"instances": True})["instances"]
            grants = [instances[p]["load_report"]["fixed_memory"]["reserved_mib"][device] for p in (active, cold)]
            assert grants == [peak, peak], grants
            return dict(controller_sha256=digest, device=device, reserved_mib=grants,
                        sampled_mib=[peak - 1, 2 * peak] if hold_low else [peak - 1, peak, 2 * peak],
                        hint_at_shortfall=early,
                        background=background["ok"], foreground=urgent["ok"], foreground_ran_between_turns=not hold_low)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("binary", "worker", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--gpu", required=True, help="physical cuda:GPU-... domain")
    parser.add_argument("--expect-early", action="store_true", help="replay the former handoff behavior")
    parser.add_argument("--hold-low", action="store_true", help="maintain pressure until the active request finishes")
    args = parser.parse_args()
    args.output.write_text(json.dumps(replay(args.binary.resolve(), args.worker.absolute(), args.gpu,
                                            expect_early=args.expect_early, hold_low=args.hold_low), indent=2) + "\n")
