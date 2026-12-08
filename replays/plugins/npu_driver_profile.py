"""Check measured graph budgets and their effect on admission with real Intel NPU workers."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from replays.runtime.compute_health import wait_for
from tests.harness.intel_npu import tensor
from tests.harness.npu_batch import package
from tests.harness.package_checkpoints import serve
from tests.harness.service import ROOT, call


def catalog(folder, profile):
    args = [sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", folder]
    if profile:
        args += ["--profile-device", "intel-npu"]
    return json.loads(subprocess.check_output(args))


def trial(root, fixture, pair):
    # Use a shared artifact with six independent handles to cross a MiB rounding boundary.
    folder = root / "ensemble"
    folder.mkdir()
    spec = json.loads((fixture / "intel-npu.json").read_text())
    name = spec["blob"]
    shutil.copyfile(fixture / name, folder / name)
    graph = {k: spec[k] for k in ("blob", "ports", "min_graph_version", "pci_ids")}
    manifest = {
        "abi": 1,
        "model": "ensemble",
        "tasks": ["predict"],
        "files": [name],
        "targets": {
            "intel-npu": {
                "resident_mib": {"cpu:0": 1},
                "work_mib": {"cpu:0": 1},
                "session_mib": {},
                "provider_options": {"graphs": {str(i): graph for i in range(6)}},
            }
        },
    }
    (folder / "muxrt_model.py").write_text(
        "MUXRT_MODEL = "
        + repr(manifest)
        + """
from array import array
def load_model(context):
    graphs = context["provider"]["graphs"]
    def predict(task, data):
        values = array("f", data["values"])
        return [list(graph({"Input3": values})["Plus214_Output_0"]) for graph in graphs.values()]
    return predict
"""
    )
    (initial,) = catalog(folder, False)["plans"]
    calibrated = catalog(folder, True)
    (plan,) = calibrated["plans"]
    profile = plan["options"]["npu_memory_profile"]
    (sample,) = profile["graphs"].values()
    assert (
        initial["resident_mib"]["cpu:0"] == 1
        and "npu_memory_profile" not in initial["options"]
    )
    ddr = sample["context_ddr_bytes"]
    storage = sample["npu_graph_storage"]
    assert ddr["after_forward"] > storage["port_bytes"]
    per_graph = storage["blob_bytes"] + max(
        ddr["ready"], ddr["after_forward"], storage["port_bytes"]
    )
    assert profile["base_graph_bytes"] == 6 * per_graph
    resident = plan["resident_mib"]["cpu:0"]
    assert (
        resident == (6 * per_graph * 115 + 100 * (1 << 20) - 1) // (100 * (1 << 20))
        and resident > 1
    )
    env = dict(os.environ, MUXRT_CACHE=str(root / "cache"))
    calibrated["devices"]["cpu:0"] = resident
    with serve(root, calibrated, env) as sock:
        call(sock, {"start_model": plan["id"]})

        def state():
            return call(sock, {"instances": True})["instances"][plan["id"]]

        denied = wait_for(
            state,
            lambda s: (
                (s["lifecycle"] or {}).get("prewarm", {}).get("status")
                == "skipped_capacity"
            ),
        )
        assert denied["state"] == "unloaded"
    calibrated["devices"]["cpu:0"] = resident + 1
    dataset = fixture / "test_data_set_0"
    (inputs,) = tensor(dataset / "input_0.pb").values()
    (expected,) = tensor(dataset / "output_0.pb").values()
    with serve(root, calibrated, env) as sock:
        reply = call(
            sock,
            {
                "id": "real",
                "plan": plan["id"],
                "task": "predict",
                "input": {"values": inputs["values"]},
            },
        )
        assert len(reply["ok"]) == 6
        for values in reply["ok"]:
            assert len(values) == len(expected["values"]) and all(
                abs(a - b) <= 0.1 + 0.02 * abs(b)
                for a, b in zip(values, expected["values"])
            )
        charge = call(sock, {"resources": True})["domains"]["cpu:0"]["reserved_mib"]
        assert charge == resident

    native = root / "native"
    native.mkdir()
    (original,) = package(native, fixture, pair, batch_resident_mib="auto")["plans"]
    native_config = catalog(native, True)
    (direct,) = native_config["plans"]
    assert direct["resident_mib"] == original["resident_mib"]
    fixed = direct["options"]["npu_memory_profile"]
    assert set(fixed["graphs"]) == {
        direct["options"]["sha256"],
        direct["options"]["batch_graphs"]["2"]["sha256"],
    }
    assert (
        direct["batch_resident_mib"]["2"]["cpu:0"]
        >= original["batch_resident_mib"]["2"]["cpu:0"]
    )
    with serve(root, native_config, env) as sock:
        receipt = call(
            sock,
            {
                "id": "native",
                "plan": direct["id"],
                "task": direct["tasks"][0],
                "input": {"tensors": tensor(dataset / "input_0.pb")},
                "trace": True,
            },
        )
        measured = receipt["trace"][-1]["resources"]["npu_context_ddr_bytes"]
        assert (
            measured
            == fixed["graphs"][direct["options"]["sha256"]]["context_ddr_bytes"][
                "after_forward"
            ]
        )
    direct["options"]["memory_profile_target"]["driver_version"] ^= 1
    with serve(root, native_config, env) as sock:
        call(sock, {"start_model": direct["id"]})
        state = wait_for(
            lambda: call(sock, {"instances": True})["instances"][direct["id"]],
            lambda r: (
                (r["lifecycle"] or {}).get("prewarm", {}).get("status") == "failed"
            ),
        )
        error = state["lifecycle"]["prewarm"]["error"]
        assert "profile target changed" in error
        assert call(sock, {"resources": True})["domains"]["cpu:0"]["reserved_mib"] == 0
    return {
        "native_first_forward_ddr_bytes": measured,
        "incompatible_driver_error": error,
        "native": fixed,
        "calibrated_width_grants": direct["batch_resident_mib"],
        "callable": profile,
        "independent_contexts": 6,
        "declared_resident_mib": 1,
        "calibrated_resident_mib": resident,
        "underfunded": denied["lifecycle"]["prewarm"],
        "post_inference_resident_charge_mib": charge,
        "reference_outputs_checked": 6,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("fixture", "pair", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        report = trial(Path(tmp), args.fixture, args.pair)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
