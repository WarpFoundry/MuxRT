"""Run an out-of-tree weighted map through SDK and service with an opaque launcher."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from tests.harness.package_checkpoints import serve
from tests.harness.service import ROOT, call


def trial(folder, python, queue_alias=None):
    package = folder / "affine"
    package.mkdir()
    declaration = {
        "abi": 1,
        "tasks": ["transform"],
        "files": ["weights"],
        "targets": {
            "cuda": {
                "resident_mib": {"$device": 384},
                "work_mib": {"$device": 16},
                "session_mib": {},
                "memory_profile": {
                    "margin_percent": 15,
                    "cases": [{"task": "transform", "inputs": [[2, 4]]}],
                },
            }
        },
    }
    (package / "weights").write_text("3 -2")
    (package / "muxrt_model.py").write_text(
        "MUXRT_MODEL = "
        + repr(declaration)
        + """
import torch

def load_model(context):
    weights = list(map(int, (context["root"] / "weights").read_text().split()))
    w = torch.tensor(weights, device="cuda")
    def transform(task, data):
        return int((w * torch.tensor(data, device="cuda")).sum().item())
    return transform
"""
    )
    # The launcher name and identity protocol are independent of the worker's implementation.
    launcher = folder / "accelerator-launch"
    launcher.write_text(
        "#!"
        + sys.executable
        + """
import os, pathlib, sys
if sys.argv[1:] == ["--dependency-id"]:
    print(pathlib.Path(__file__).with_name("dependency.json").read_text())
else:
    exe = os.environ["AFFINE_INTERPRETER"]
    os.execv(exe, [exe, *sys.argv[1:]])
"""
    )
    launcher.chmod(0o755)
    cfg = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                ROOT / "src/products/muxrt/tools/catalog.py",
                package,
                "--python",
                launcher,
                "--gpu-only",
            ]
        )
    )
    (plan,) = cfg["plans"]
    physical = plan["compute"][0]
    if queue_alias:
        plan["compute"] = [queue_alias]
        for mapping in (plan.get("requires", {}), cfg["features"], cfg["compute_devices"]):
            if physical in mapping:
                mapping[queue_alias] = mapping.pop(physical)
        # This fixture changes the queue name, while the driver still reports the physical UUID.
        cfg.pop("compute_probes", None)
    worker = cfg["plugins"][plan["plugin"]]
    assert worker["profile_identity_args"]
    worker["profile_identity_args"] = ["--dependency-id"]
    worker["env"]["AFFINE_INTERPRETER"] = str(python)
    cache = folder / "cache"
    env = dict(os.environ, MUXRT_CACHE=str(cache))
    marker = folder / "dependency.json"
    job = dict(id="apply", task="transform", input=[2, 4])
    expected = 2 * 3 + 4 * (-2)
    reports = []
    for revision in (1, 1, 2, None, 2):
        marker.write_text(
            json.dumps({"revision": revision}) if revision else "unavailable"
        )
        with serve(folder, cfg, env) as socket:
            reply = call(socket, job)
            assert reply.get("ok") == expected, (reply, call(socket, {"instances": True}))
            life = call(socket, {"instances": True})["instances"][plan["id"]][
                "lifecycle"
            ]
            reports.append(life["memory_profile"])
    assert all(r["device"] == physical for r in reports)
    assert [r["source"] for r in reports] == [
        "measured",
        "cache",
        "measured",
        "measured",
        "cache",
    ]
    assert (
        reports[0]["key"] == reports[1]["key"] != reports[2]["key"] == reports[4]["key"]
    )
    assert len(list((cache / "memory-profiles").glob("*.json"))) == 2
    sdk = subprocess.run(
        [
            ROOT / "target/release/examples/stream_input",
            folder / "catalog.json",
            plan["id"],
        ],
        input=json.dumps(job) + "\n",
        text=True,
        capture_output=True,
        check=True,
        env=env,
    )
    assert json.loads(sdk.stdout)["ok"] == expected
    tier_report = {}
    if queue_alias:
        # Elastic tiers measure terminal work on demand after startup.
        plan.pop("fixed_memory", None)
        plan.pop("memory_profile")
        plan["execution_tiers"] = [dict(id="pair", task=job["task"], width=1, floor_mib=2,
                                        lengths={})]
        with serve(folder, cfg, env) as socket:
            reply = call(socket, job)
            assert reply.get("ok") == expected, reply
            report = call(socket, {"instances": True})["instances"][plan["id"]]["execution_tiers"]["pair"]
            assert report["workspace"][physical] >= 2 and queue_alias not in report["workspace"], report
            tier_report["terminal_tier"] = report

    return {
        **tier_report,
        "device": plan["compute"][0],
        "physical_domain": physical,
        "task": job["task"],
        "service_and_sdk_output": expected,
        "revisions": [1, 1, 2, None, 2],
        "measurements": [
            {k: row[k] for k in ("source", "key", "resident_with_pool_mib")}
            for row in reports
        ],
        "cached_profiles": 2,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("python", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--queue-alias")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result = trial(Path(tmp), args.python.resolve(), args.queue_alias)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
