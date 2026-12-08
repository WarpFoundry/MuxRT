"""Replay standalone and service launches against a controlled live host-memory reading."""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer
from replays.runtime.compute_health import wait_for
from replays.plugins.http_model_package import application
from replays.plugins.http_model_package import request as http_request
from tests.harness.intel_npu import tensor
from tests.harness.package_checkpoints import serve
from tests.harness.service import ROOT, call


def trial(root, fixture):
    config = json.loads(
        subprocess.check_output([sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", fixture])
    )
    (plan,) = config["plans"]
    peer = dict(plan, id=plan["id"] + "-peer", model="peer")
    config["plans"].append(peer)
    host = "cpu:0"
    required = plan["resident_mib"][host] + plan["work_mib"][host]
    config["devices"][host] = required * 3
    # Isolate the last check before the worker starts from the service's periodic probe.
    config["live_probe"] = False
    config["restart"] = {"backoff_ms": [60_000], "cooldown_ms": 60_000}
    cap = root / "free-mib"
    cap.write_text(str(3 * required))
    probe = config["memory_probes"]["linux-host"]["command"]
    command = [probe["program"], *probe["args"]]
    probe.update(
        program=sys.executable,
        args=[
            "-c",
            """
import json, pathlib, subprocess, sys
sample = json.loads(subprocess.check_output(sys.argv[2:]))
sample["cpu:0"] = min(sample["cpu:0"], int(pathlib.Path(sys.argv[1]).read_text()))
print(json.dumps(sample))
""",
            str(cap),
            *command,
        ],
    )
    env = dict(os.environ, MUXRT_CACHE=str(root / "cache"))
    dataset = fixture / "test_data_set_0"
    inputs = {"tensors": tensor(dataset / "input_0.pb")}
    expected = tensor(dataset / "output_0.pb")
    request = {"id": "digit", "task": plan["tasks"][0], "input": inputs, "trace": True}

    def direct(path):
        return subprocess.run(
            [ROOT / "target/release/examples/stream_input", path, peer["id"]],
            check=False,
            input=json.dumps(request) + "\n",
            text=True,
            capture_output=True,
            timeout=30,
            env=env,
        )

    with serve(root, config, env) as sock:

        def business(ident):
            receipt = call(sock, dict(request, id=ident, plan=plan["id"]))
            return receipt["ok"], receipt["trace"][-1]["resources"]["worker_pid"]

        output, pid = business("first")
        for name, reference in expected.items():
            values = output["tensors"][name]["values"]
            assert len(values) == len(reference["values"]) and all(
                abs(v - r) <= 0.1 + 0.02 * abs(r)
                for v, r in zip(values, reference["values"])
            )
        path = root / "catalog.json"
        cap.write_text(str(required - 1))
        refused = direct(path)
        assert (
            refused.returncode
            and "cpu:0" in refused.stderr
            and f"free {required - 1} MiB" in refused.stderr
        ), (refused.returncode, refused.stderr)
        call(sock, {"start_model": peer["id"]})

        def status():
            return call(sock, {"instances": True})["instances"][peer["id"]]

        failed = wait_for(
            status,
            lambda row: (
                (row["lifecycle"] or {}).get("prewarm", {}).get("status")
                == "skipped_capacity"
            ),
        )
        reason = failed["lifecycle"]["prewarm"]["error"]
        assert failed["recovery"] is None and "last_failure" not in failed["lifecycle"]
        assert failed["lifecycle"]["prewarm"]["domains"] == [host]
        assert f"free {required - 1} MiB" in reason
        rejected_job = call(sock, dict(request, id="denied-job", plan=peer["id"]))
        assert f"free {required - 1} MiB" in rejected_job["error"], rejected_job
        assert rejected_job["error_kind"] == "launch_capacity_denied"
        assert rejected_job["domain"] == host

        async def http_denial():
            async with TestClient(
                TestServer(application(sock, enabled=["native"]))
            ) as client:
                return await http_request(
                    client,
                    "infer",
                    dict(request, id="http", plan=peer["id"]),
                    status=503,
                )

        http = asyncio.run(http_denial())
        assert http["error_kind"] == "launch_capacity_denied" and http["domain"] == host
        assert status()["recovery"] is None
        assert business("still-running") == (output, pid)
        cap.write_text(str(required))
        accepted = direct(path)
        assert (
            accepted.returncode == 0 and json.loads(accepted.stdout)["ok"] == output
        ), accepted.stderr
        # A deployment ceiling can be tighter than the live reading.
        config["devices"][host] = required - 1
        smaller = root / "small.json"
        smaller.write_text(json.dumps(config))
        limited = direct(smaller)
        assert (
            limited.returncode and f"device budget {required - 1} MiB" in limited.stderr
        )
        charge = call(sock, {"resources": True})["domains"][host]["reserved_mib"]
        assert charge == plan["resident_mib"][host]
        call(sock, {"start_model": peer["id"]})
        ready = wait_for(status, lambda row: row["state"] == "ready")
        assert ready["recovery"] is None
        reply = call(sock, dict(request, id="recovered", plan=peer["id"]))
        assert reply["ok"] == output
        final_charge = call(sock, {"resources": True})["domains"][host]["reserved_mib"]
        assert final_charge == 2 * charge
    return {
        "device": plan["compute"][0],
        "startup_need_mib": required,
        "sdk_at_lower_reading": refused.stderr.strip(),
        "service_at_lower_reading": reason,
        "sdk_at_exact_reading": "reference matched",
        "sdk_at_lower_configured_ceiling": limited.stderr.strip(),
        "original_worker_preserved": True,
        "after_denial_service_charge_mib": charge,
        "final_two_instance_charge_mib": final_charge,
        "prewarm_status": failed["lifecycle"]["prewarm"]["status"],
        "restart_backoff_recorded": False,
        "request_error_kind": rejected_job["error_kind"],
        "http_status_under_pressure": 503,
        "service_retry_after_recovery": "reference matched",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fixture", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        result = trial(Path(temp), args.fixture)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
