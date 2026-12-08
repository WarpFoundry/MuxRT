"""Check typed graph routing and lossless integer buffers through service, SDK and model code."""

import argparse
from array import array
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from tests.harness.package_checkpoints import serve
from tests.harness.service import ROOT, call

CASES = {
    "int8": ("b", [-128, -1, 0, 1, 2, 3, 100, 127]),
    "uint8": ("B", [0, 1, 2, 3, 127, 128, 254, 255]),
    "int16": ("h", [-32768, -129, -1, 0, 128, 702, 12000, 32767]),
    "uint16": ("H", [0, 1, 255, 256, 32767, 32768, 60000, 65535]),
    "int32": (
        "i",
        [-2147483648, -16777217, -1, 0, 1, 16777217, 2147483646, 2147483647],
    ),
    "uint32": (
        "I",
        [0, 1, 65536, 16777217, 2147483648, 2147483649, 4294967294, 4294967295],
    ),
    "fp32": ("f", [-2.0, -1.0, 0.0, 0.125, 0.25, 0.5, 1.0, 2.0]),
}


def run(package):
    cat = json.loads(
        subprocess.check_output([sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", package])
    )
    plans = {plan["profile"]: plan for plan in cat["plans"]}
    assert plans.keys() == CASES.keys() | {
        "lookup",
        "package",
        "wide-int8",
        "wide-int32",
    }, cat.get("device_probe_errors")
    rejected = cat["device_probe_errors"]
    for profile in ["underfunded-direct", "underfunded-package"]:
        (reason,) = [v for k, v in rejected.items() if "@profile=" + profile + "/" in k]
        assert "resident host bytes, budget 1048576" in reason, reason
    (device,) = plans["package"]["compute"]
    busy = Path("/sys/bus/pci/devices") / device.split(":", 1)[1] / "npu_busy_time_us"
    record = {"device": device, "ports": {}}

    def tensor(dtype, values, task="permute"):
        return {
            "task": task,
            "input": {
                "tensors": {"x": {"shape": [1, 8], "values": values, "dtype": dtype}}
            },
        }

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        env = dict(os.environ, MUXRT_CACHE=str(root / "cache"))
        with serve(root, cat, env) as sock:
            serial = 0

            def submit(request):
                nonlocal serial
                serial += 1
                return call(sock, dict(request, id=str(serial), trace=True))

            def sdk(request, plan):
                command = [
                    ROOT / "target/release/examples/stream_input",
                    root / "catalog.json",
                    plan["id"],
                ]
                raw = subprocess.check_output(
                    command,
                    input=json.dumps(dict(request, id="direct")) + "\n",
                    text=True,
                    env=env,
                )
                return json.loads(raw)["ok"]

            for dtype in [None, "unknown"]:
                reply = submit(tensor(dtype, [0] * 8))
                assert "error" in reply and "mismatch" in reply["error"], reply
            assert not call(sock, {"resources": True})["owners"]
            for dtype, (code, values) in CASES.items():
                expected = [values[i] for i in (0, 4, 1, 5, 2, 6, 3, 7)]
                request = tensor(dtype, values)
                if dtype == "fp32":
                    del request["input"]["tensors"]["x"]["dtype"]
                plan = plans[dtype]
                before = int(busy.read_text())
                reply = submit(request)
                assert reply.get("plan") == plan["id"], reply
                result = reply["ok"]["tensors"]["y"]
                assert (
                    result.get("dtype", "fp32") == dtype
                    and result["values"] == expected
                ), (dtype, result, expected)
                if dtype != "fp32":
                    assert all(type(n) is int for n in result["values"])
                assert sdk(request, plan) == reply["ok"]
                wrapped = dict(
                    task="buffers",
                    input=dict(
                        format=code, values=values, graphs=[dtype], readonly=True
                    ),
                )
                peer = submit(wrapped)
                assert peer.get("ok") == {"format": code, "values": expected}, peer
                assert sdk(wrapped, plans["package"]) == peer["ok"]
                delta = int(busy.read_text()) - before
                assert delta > 0
                load = call(sock, {"instances": True})["instances"][plan["id"]][
                    "load_report"
                ]
                storage = load["npu_graph_storage"]
                assert storage["port_bytes"] == 16 * array(code).itemsize
                record["ports"][dtype] = dict(
                    output=expected,
                    port_bytes=storage["port_bytes"],
                    busy_delta_us=delta,
                )

            broad = {}
            for dtype in ["int8", "int32"]:
                n = 256 * 1024
                values = [(j % 127) - 63 for j in range(n)]
                req = tensor(dtype, values)
                req["input"]["tensors"]["x"]["shape"] = [256, 1024]
                out = submit(req)
                plan = plans["wide-" + dtype]
                assert out["plan"] == plan["id"]
                y = out["ok"]["tensors"]["y"]
                assert y["dtype"] == dtype and y["shape"] == [256, 1024]
                assert y["values"] == [
                    values[j * 256 + i] for i in range(256) for j in range(1024)
                ]
                owner = call(sock, {"instances": True})["instances"][plan["id"]][
                    "load_report"
                ]
                broad[dtype] = owner["npu_graph_storage"]
            assert (
                broad["int8"]["port_bytes"] == 524288
                and broad["int32"]["port_bytes"] == 2097152
            )
            record["equal_shape_storage"] = broad
            record["underfunded_profiles_excluded"] = ["direct", "package"]

            # An INT32 index table produces INT8 codes. Its output flows directly into a different graph.
            indices = [7, 3, 0, 4, 2, 5, 1, 6]
            codes = [-1, 127, -128, -61, -7, 0, 33, 82]
            lookup = tensor("int32", indices, task="lookup")
            assert sdk(lookup, plans["lookup"])["tensors"]["y"] == {
                "shape": [1, 8],
                "dtype": "int8",
                "values": codes,
            }
            chained = submit(
                dict(
                    task="buffers",
                    input={
                        "format": "i",
                        "values": indices,
                        "graphs": ["lookup", "int8"],
                    },
                )
            )
            assert chained["ok"] == {
                "format": "b",
                "values": [codes[i] for i in (0, 4, 1, 5, 2, 6, 3, 7)],
            }, chained
            record["chained_lookup"] = chained["ok"]
            load = call(sock, {"instances": True})["instances"][plans["package"]["id"]][
                "load_report"
            ]
            record["combined_port_bytes"] = load["npu_graph_storage"]["port_bytes"]
            assert (
                record["combined_port_bytes"]
                == sum(r["port_bytes"] for r in record["ports"].values()) + 40
            )
            for dtype, bad in [
                ("int8", 128),
                ("uint8", -1),
                ("int16", 0.25),
                ("int32", 2**31),
                ("uint32", 2**32),
                ("int8", True),
            ]:
                err = submit(tensor(dtype, [bad] * 8))
                assert "outside declared element type" in err.get("error", ""), err
            wrong = submit(
                dict(
                    task="buffers",
                    input={"format": "B", "values": [1] * 8, "graphs": ["int8"]},
                )
            )
            assert "native int8" in wrong.get("error", ""), wrong
            assert (
                submit(tensor("int8", [1] * 8))["ok"]["tensors"]["y"]["values"]
                == [1] * 8
            )
            record["invalid_inputs_rejected"] = 9
        # Hand-edited or previously distributed catalogs still undergo checks at load time.
        plan = plans["int8"]
        ports = dict(plan["options"]["ports"])
        ports["x"] = dict(ports["x"], dtype="uint8")
        mismatched = dict(plan, options=dict(plan["options"], ports=ports))
        underfunded = dict(plans["wide-int32"], resident_mib={"cpu:0": 1})
        for stale, reason in [
            (mismatched, "compiled graph signature differs"),
            (underfunded, "exceeds resident host budget"),
        ]:
            path = root / "stale.json"
            path.write_text(json.dumps(dict(cat, plans=[stale])))
            failed = subprocess.run(
                [ROOT / "target/release/examples/stream_input", path, stale["id"]],
                input="",
                text=True,
                env=env,
                capture_output=True,
            )
            assert failed.returncode and reason in failed.stderr, failed.stderr
        record["stale_type_and_budget_rejected"] = True
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("package", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.package.resolve()), indent=2) + "\n")
