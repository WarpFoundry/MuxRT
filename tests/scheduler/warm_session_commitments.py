"""Replay a short free-memory drop while another GPU session owns an unbacked grant."""

import argparse
import copy
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tests.scheduler.device_headroom import catalog, set_control, wait_domain
from tests.runtime.package_checkpoints import job, serve
from tests.integration.service import ROOT, call


def replay(folder, source, binary, expect_retention):
    config = copy.deepcopy(source)
    (template,) = config["plans"]
    (device,) = template["compute"]
    plans = []
    for name in ("donor", "held", "incoming"):
        plan = copy.deepcopy(template)
        plan["id"] = name
        for key in ("phase_work_mib", "batch_work_mib", "step_batch"):
            plan.pop(key, None)
        plans.append(plan)
    # Make the donor's measured restart cost longer than the one-second probe cadence.
    worker = config["plugins"][template["plugin"]]
    config["plugins"]["slow-start"] = worker | {
        "program": "/bin/sh",
        "args": [
            "-c",
            'sleep 1.5 && exec "$@"',
            "donor",
            worker["program"],
            *worker["args"],
        ],
    }
    plans[0]["plugin"] = "slow-start"
    plans[1]["session_mib"][device] = 24
    plans[1]["lazy_session_domains"] = [device]
    plans[2]["resident_mib"][device] = 440
    config.update(plans=plans, pressure_migration=False)
    control = folder / "gpu-sample.json"
    config["memory_probes"]["cuda"]["command"] = {
        "program": "/bin/cat",
        "args": [str(control)],
    }

    def sample(n):
        set_control(control, json.dumps({device: n}))

    def request(plan):
        task = "guided-latent" if plan == "held" else "sample-latent"
        return job(plan) | {"plan": plan, "task": task}

    sample(540)
    env = os.environ | {
        "MUXRT_CACHE": str(folder / "cache"),
        "MUXRT_POLICY": "interactive",
    }
    with serve(folder, config, env, binary=binary) as sock:
        control_output = call(sock, request("donor"))["ok"]
        assert call(sock, request("held"))["partial"] == {"completed_noise_steps": 1}
        high = wait_domain(sock, device, lambda row: row["grantable_mib"] == 516)
        load_ms = call(sock, {"instances": True})["instances"]["donor"]["lifecycle"][
            "last_load_ms"
        ]
        sample(485)
        low = wait_domain(sock, device, lambda row: row["grantable_mib"] == 461)
        with ThreadPoolExecutor(1) as clients:
            pending = clients.submit(call, sock, request("incoming"))
            try:
                start = time.monotonic()
                observed = []
                while time.monotonic() - start < min(0.30, load_ms / 2000):
                    status = call(sock, {"instances": True})["instances"]["donor"][
                        "state"
                    ]
                    observed.append(status)
                    time.sleep(0.01)
                assert not pending.done()
            finally:
                sample(540)
            incoming = pending.result(timeout=20)
        held = call(
            sock,
            {
                "append_input": "held",
                "chunk": {"sequence": 0, "end": True, "data": {"offset": [0, 0]}},
            },
        )
        assert incoming["ok"] == held["ok"] == control_output
        resident = (
            call(sock, {"instances": True})["instances"]["donor"]["state"] == "ready"
        )
        assert observed and resident == expect_retention, (observed, resident, load_ms)
        return {
            "raw_free_mib": [high["observed_free_mib"], low["observed_free_mib"]],
            "grantable_mib": [high["grantable_mib"], low["grantable_mib"]],
            "cold_request_mib": 473,
            "injected_donor_start_ms": 1500,
            "measured_reload_ms": load_ms,
            "donor_states_during_drop": sorted(set(observed)),
            "donor_resident_after_recovery": resident,
            "all_three_outputs_equal": True,
            "latent": incoming["ok"]["latent"],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("python", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline-engine", type=Path)
    args = parser.parse_args()
    cfg = catalog(
        ROOT / "products/muxrt/examples/latent_denoiser",
        "--gpu-only",
        "--python",
        args.python.resolve(),
    )
    report = {}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if args.baseline_engine:
            report["before"] = replay(
                folder, cfg, args.baseline_engine.resolve(), False
            )
        report["after"] = replay(folder, cfg, ROOT / "target/release/muxrt", True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
