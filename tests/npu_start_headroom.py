"""Manually start the Intel NPU worker while its shared host domain changes availability."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from compute_health import wait_for
from device_headroom import set_control
from intel_npu import tensor
from npu_batch import package
from package_checkpoints import serve
from service import call


def trial(root, fixture, pair):
    model = root / "model"
    model.mkdir()
    config = package(model, fixture, pair)
    (plan,) = config["plans"]
    (device,) = plan["compute"]
    domain = "cpu:0"
    required = plan["resident_mib"][domain] + plan["load_work_mib"][domain]
    cap = root / "available"
    set_control(cap, "unlimited")
    probe = next(
        p["command"] for p in config["memory_probes"].values() if domain in p["domains"]
    )
    wrapper = root / "cap.py"
    wrapper.write_text("""import json, subprocess, sys
domain, cap = sys.argv[1:3]
sample = json.loads(subprocess.check_output(sys.argv[3:]))
limit = open(cap).read()
if limit != "unlimited":
    sample[domain] = min(sample[domain], int(limit))
print(json.dumps(sample))
""")
    probe.update(
        args=[str(wrapper), domain, str(cap), probe["program"], *probe.get("args", [])],
        program=sys.executable,
    )
    sample = fixture / "test_data_set_0"
    ((out_name, expected),) = tensor(sample / "output_0.pb").items()
    with serve(root, config, os.environ | {"EDGE_CACHE": str(root / "cache")}) as sock:

        def memory():
            return call(sock, {"resources": True})["domains"][domain]

        def state():
            return call(sock, {"instances": True})["instances"][plan["id"]]

        before = wait_for(memory, lambda m: m["grantable_mib"] > required)
        set_control(cap, str(required - 1))
        call(sock, {"start_model": plan["id"]})
        denied = wait_for(
            state,
            lambda i: (
                (i["lifecycle"] or {}).get("prewarm", {}).get("status")
                == "skipped_capacity"
            ),
        )
        assert denied["state"] == "unloaded" and denied["lifecycle"]["prewarm"][
            "domains"
        ] == [domain]
        low = memory()
        assert low["grantable_mib"] == required - 1 and low["reserved_mib"] == 0
        set_control(cap, "unlimited")
        call(sock, {"start_model": plan["id"]})
        ready = wait_for(state, lambda i: i["state"] == "ready")
        reply = call(
            sock,
            {
                "plan": plan["id"],
                "id": "first-image",
                "task": plan["tasks"][0],
                "trace": True,
                "input": {"tensors": tensor(sample / "input_0.pb")},
            },
        )
        values = reply["ok"]["tensors"][out_name]["values"]
        oracle = expected["values"]
        assert len(values) == len(oracle) and all(
            abs(a - b) <= 0.1 + 0.02 * abs(b) for a, b in zip(values, oracle)
        )
        assert values.index(max(values)) == oracle.index(max(oracle))
        info = reply["trace"][0]["resources"]
        assert info["completed_submissions"] >= 1
        return {
            "queue": device,
            "memory_domain": domain,
            "graph_sha256": plan["options"]["sha256"],
            "startup_required_mib": required,
            "controlled_host_probe_cap_mib": required - 1,
            "grantable_before_mib": before["grantable_mib"],
            "denied": denied["lifecycle"]["prewarm"],
            "reserved_after_denial_mib": low["reserved_mib"],
            "retry_prewarm": ready["lifecycle"]["prewarm"]["status"],
            "completed_submissions": info["completed_submissions"],
            "class": values.index(max(values)),
            "max_absolute_error": max(abs(a - b) for a, b in zip(values, oracle)),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fixture", "pair", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result = trial(Path(tmp), args.fixture, args.pair)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
