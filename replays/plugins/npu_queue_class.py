"""Run a three-stage Intel NPU release on a queue named by an external provider."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from tests.harness.service import ROOT, call
from tests.harness.package_checkpoints import measured_service

sys.path[:0] = [str(ROOT / "src/platform/python"), str(ROOT / "src")]
from runtime.model_package import definition

REGISTRATION = """
from pathlib import Path
from plugins.devices.intel_npu import device_plugin as intel

PLUGIN_ID = intel.PLUGIN_ID
DEVICE_ABI = 1

def probe():
    report = intel.probe()
    return dict(domains=report["domains"], compute={
        "tile:" + queue.split(":", 1)[1]: dict(info, device_class="npu", driver_queue=queue)
        for queue, info in report["compute"].items()
    })

def bind_package(queue, target, release):
    worker, command, options = intel.bind_package(queue, target, release)
    options.update(driver_queue=queue["driver_queue"], package_context=str(Path(__file__).with_name("context.py")))
    return worker, command, options
"""

CONTEXT = """
from plugins.devices.intel_npu import graph_context

def load_context(plan):
    return graph_context.load_context(dict(plan, compute=[plan["options"]["driver_queue"]]))
"""


def trial(package, binary, sdk=None):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        release = root / "release"
        shutil.copytree(package, release)
        entry = "muxrt_model.py"
        spec = definition((release / entry).read_bytes())
        spec.update(entrypoint="muxrt_model:load_model", files=[entry, *spec["files"]])
        target = spec["targets"]["intel-npu"]
        target["files"] = [entry, *target["files"]]
        provider = target["stage_composition"]["providers"]["compiled-ddim"]
        provider["devices"].append("tile")
        provider["memory_backings"] = ["worker-fixed"]
        (release / "muxrt_model.json").write_text(json.dumps(spec))
        registration = root / "device.py"
        registration.write_text(REGISTRATION)
        (root / "context.py").write_text(CONTEXT)
        dep = root / "deployment.json"
        env = dict(os.environ, MUXRT_CACHE=str(root / "cache"))
        command = [sys.executable, ROOT / "src/products/muxrt/tools/catalog.py", "--deployment", dep,
                   "--disable-device-plugin", "cuda"]
        data = {"noise": [0.5, -0.25]}
        records = []
        for mode in ("builtin", "external"):
            dep.write_text(json.dumps(dict(models=[dict(path="release", device="npu", prewarm=False)])))
            args = command if mode == "builtin" else [*command, "--device-plugin", registration]
            catalog = json.loads(subprocess.check_output(args, env=env))
            (plan,) = catalog["plans"]
            (queue,) = plan["compute"]
            prefix, bdf = queue.split(":", 1)
            assert prefix == ("npu" if mode == "builtin" else "tile")
            busy = Path("/sys/bus/pci/devices") / bdf / "npu_busy_time_us"
            service_input, service_env = catalog, env
            if mode == "external":
                # Start from user intent. The host report already contains the live probe result.
                inventory = {key: catalog[key] for key in
                             ("devices", "compute_devices", "features", "memory_probes", "compute_probes")}
                inventory["provider_overrides"] = {"intel-npu": str(registration)}
                program = root / "inventory"
                program.write_text(f"#!{sys.executable}\nprint({json.dumps(inventory)!r})\n")
                program.chmod(0o755)
                service_input = json.loads(dep.read_text())
                service_env = dict(env, MUXRT_DEVICE_INVENTORY=str(program))
            with measured_service(root, service_input, service_env, binary=binary) as (sock, digest):
                start = int(busy.read_text())
                reply = call(sock, dict(id="image", model=plan["model"], task="sample-latent",
                                        input=data, trace=True))
                assert reply.get("ok", {}).get("device") == queue, reply
                delta = int(busy.read_text()) - start
                assert delta > 0
                report = call(sock, {"instances": True})["instances"][plan["id"]]["load_report"]
                fixed = report["fixed_memory"]
                assert fixed["receipt"]["backed_bytes"] > 0 and fixed["reserved_mib"]["cpu:0"] > 0
                records.append(dict(queue=queue, input="deployment" if mode == "external" else "catalog",
                                    graph=report["stage_bindings"], fixed=fixed,
                                    revision=plan["options"]["revision"], busy_us=delta,
                                    phases=[t["phase"] for t in reply["trace"]],
                                    output=reply["ok"], controller_sha256=digest))
            if sdk and mode == "external":
                initial = int(busy.read_text())
                request = dict(id="offline", plan=plan["id"], task="sample-latent", input=data)
                offline = json.loads(subprocess.check_output(
                    [sdk, dep, plan["id"]], env=service_env, input=json.dumps(request) + "\n", text=True))
                elapsed = int(busy.read_text()) - initial
                assert offline.get("ok") == reply["ok"] and elapsed > 0, offline
                records[-1]["sdk"] = dict(output=offline["ok"], busy_us=elapsed,
                                          binary_sha256=sha256(sdk.read_bytes()).hexdigest())
        base, external = records
        for key in ("revision", "graph", "phases", "controller_sha256"):
            assert base[key] == external[key]
        assert base["fixed"]["reserved_mib"] == external["fixed"]["reserved_mib"]
        assert base["output"]["latent"] == external["output"]["latent"]
        return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("package", "binary", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--sdk", type=Path, help="also run the external deployment through the offline SDK example")
    args = parser.parse_args()
    args.output.write_text(json.dumps(trial(args.package, args.binary.resolve(), args.sdk), indent=2) + "\n")
