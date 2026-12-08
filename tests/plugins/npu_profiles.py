"""Run two fixed graphs of one MNIST revision on the same Intel NPU."""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import pprint
import shutil
import subprocess
import sys
import tempfile
from threading import Thread

import numpy as np

from tests.plugins.intel_npu import sha, tensor
from tests.runtime.package_checkpoints import serve
from tests.integration.service import ROOT, call


def model_package(root, fixture, pair):
    single = json.loads((fixture / "intel-npu.json").read_text())
    for source, name in [(fixture / "mnist.blob", "single.blob"), (pair, "pair.blob")]:
        shutil.copyfile(source, root / name)
    profiles = []
    for n, name in [(1, "single"), (2, "pair")]:
        blob = name + ".blob"
        ports = {
            key: dict(port, shape=[n, *port["shape"][1:]])
            for key, port in single["ports"].items()
        }
        profiles.append(
            {
                "profile": name,
                "files": [blob],
                "provider_options": {
                    "blob": blob,
                    "ports": ports,
                    "pci_ids": single["pci_ids"],
                    "min_graph_version": single["min_graph_version"],
                },
                **{
                    field: {"cpu:0": single[field]}
                    for field in ["resident_mib", "work_mib", "session_mib"]
                },
            }
        )
    spec = {
        "model": "mnist-12",
        "abi": 1,
        "tasks": single["tasks"],
        "files": ["single.blob", "pair.blob"],
        "targets": {"intel-npu": profiles},
    }
    (root / "muxrt_model.py").write_text("MUXRT_MODEL = " + pprint.pformat(spec) + "\n")


def trial(fixture, pair):
    official = json.loads((ROOT / "tests/evidence/intel-npu/gpu-npu.json").read_text())
    assert sha(fixture / "mnist.blob") == official["graph_sha256"]
    dataset = fixture / "test_data_set_0"
    assert all(
        sha(dataset / name) == official["upstream"][name]
        for name in ["input_0.pb", "output_0.pb"]
    )
    ((key, image),) = tensor(dataset / "input_0.pb").items()
    ((out_key, expected),) = tensor(dataset / "output_0.pb").items()
    values = np.array(image["values"]).reshape(1, 1, 28, 28)
    reflected = values[:, :, :, ::-1]
    requests = []

    class Fetch(SimpleHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            super().do_GET()

        def log_message(self, *args):
            pass

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        package = root / "mnist"
        package.mkdir()
        model_package(package, fixture, pair)
        catalog = json.loads(
            subprocess.check_output(
                [sys.executable, ROOT / "products/muxrt/tools/catalog.py", package]
            )
        )
        plans = {p["profile"]: p for p in catalog["plans"]}
        assert set(plans) == {"single", "pair"}
        (revision,) = {p["options"]["revision"] for p in plans.values()}
        (device,) = {p["compute"][0] for p in plans.values()}
        busy = (
            Path("/sys/bus/pci/devices") / device.split(":", 1)[1] / "npu_busy_time_us"
        )
        capacity = max(
            sum(p[k]["cpu:0"] for k in ["resident_mib", "work_mib", "session_mib"])
            for p in plans.values()
        )
        catalog["devices"]["cpu:0"] = capacity
        env = dict(os.environ, MUXRT_CACHE=str(root / "cache"))

        def job(ident, x):
            return dict(
                id=ident,
                model="mnist-12",
                revision=revision,
                task="classify-image",
                trace=True,
                input={
                    "tensors": {
                        key: {"shape": list(x.shape), "values": x.flatten().tolist()}
                    }
                },
            )

        history = []
        with ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(Fetch, directory=package)
        ) as server:
            for name, plan in plans.items():
                assert set(plan["release"]) == {"muxrt_model.py", name + ".blob"}
                for role, item in plan["release"].items():
                    item["source"] = f"http://127.0.0.1:{server.server_port}/{role}"
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                with serve(root, catalog, env) as sock:

                    def infer(ident, x, profile):
                        start = int(busy.read_text())
                        row = call(sock, job(ident, x))
                        delta = int(busy.read_text()) - start
                        assert row.get("plan") == plans[profile]["id"] and delta > 0, (
                            row
                        )
                        scores = row["ok"]["tensors"][out_key]
                        assert scores["shape"] == [len(x), 10]
                        states = call(sock, {"instances": True})["instances"]
                        loaded = states[plans[profile]["id"]]["load_report"]
                        assert loaded["sha256"] == sha(package / (profile + ".blob")), (
                            loaded
                        )
                        owners = call(sock, {"resources": True})["owners"]
                        assert [(r["kind"], r["plan"]) for r in owners] == [
                            ("resident", plans[profile]["id"])
                        ]
                        history.append(
                            {
                                "request": ident,
                                "profile": profile,
                                "input_shape": list(x.shape),
                                "artifact_sha256": loaded["sha256"],
                                "busy_delta_us": delta,
                                "reserved_host_mib": owners[0]["reserved_mib"]["cpu:0"],
                            }
                        )
                        return np.array(scores["values"]).reshape(scores["shape"])

                    discovery = call(sock, {"models": True})
                    assert discovery["models"] == {"mnist-12": ["classify-image"]}
                    for plan in plans.values():
                        assert discovery["plans"][plan["id"]] == {
                            "profile": plan["profile"],
                            "model": plan["model"],
                            "revision": revision,
                            "compute": [device],
                            "input_equals": plan["input_equals"],
                            "input_optional": plan["input_optional"],
                            "tasks": plan["tasks"],
                        }
                    refused = call(
                        sock, job("unsupported", np.repeat(values, 3, axis=0))
                    )["error"]
                    for plan in plans.values():
                        assert plan["id"] in refused, refused
                        shape = plan["input_equals"][f"/tensors/{key}/shape"]
                        assert json.dumps(shape, separators=(",", ":")) in refused, (
                            refused
                        )
                    assert (
                        not call(sock, {"resources": True})["owners"] and not requests
                    )
                    wrong = call(
                        sock, dict(job("pinned", values), plan=plans["pair"]["id"])
                    )
                    assert "mismatch" in wrong["error"] and not requests
                    a = infer("original", values, "single")
                    b = infer("reflected", reflected, "single")
                    assert (
                        requests.count("/single.blob") == 1
                        and "/pair.blob" not in requests
                    )
                    assert not np.allclose(a, b)
                    paired = np.concatenate([values, reflected])
                    both = infer("pair", paired, "pair")
                    np.testing.assert_allclose(
                        a[0], expected["values"], atol=0.1, rtol=0.02
                    )
                    np.testing.assert_allclose(
                        both, np.concatenate([a, b]), atol=0.1, rtol=0.02
                    )
                    np.testing.assert_array_equal(infer("again", values, "single"), a)
            finally:
                server.shutdown()
                thread.join()

        assert sorted(requests) == ["/muxrt_model.py", "/pair.blob", "/single.blob"], (
            requests
        )
        sdk = json.loads(
            subprocess.check_output(
                [
                    ROOT / "target/release/examples/stream_input",
                    root / "catalog.json",
                    plans["pair"]["id"],
                ],
                input=json.dumps(job("offline", paired)) + "\n",
                text=True,
                env=env,
                timeout=30,
            )
        )
        np.testing.assert_array_equal(
            sdk["ok"]["tensors"][out_key]["values"], both.flatten()
        )
        return dict(
            device=device,
            revision=revision,
            logical_host_budget_mib=capacity,
            cold_discovery=discovery,
            unsupported_shape_error=refused,
            timeline=history,
            artifact_http_gets=requests,
            pair_output=both.tolist(),
            direct_offline_equals_service=True,
            pair_max_abs_vs_single_calls=float(
                abs(both - np.concatenate([a, b])).max()
            ),
            single_max_abs_vs_official=float(abs(a[0] - expected["values"]).max()),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mnist", type=Path)
    cli.add_argument("pair_blob", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(
        json.dumps(trial(args.mnist, args.pair_blob), indent=2) + "\n"
    )
