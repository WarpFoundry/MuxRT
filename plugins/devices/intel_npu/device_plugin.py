"""Bind Intel native graph artifacts to compatible NPU queues and shared host memory."""
import json
import os
from pathlib import Path
import subprocess

from .inventory import inventory

PLUGIN_ID = "intel-npu"
DEVICE_ABI = 1
ROOT = Path(__file__).resolve().parents[3]


def worker():
    binary = os.environ.get("EDGE_INTEL_NPU_WORKER", str(ROOT / "build/edge_npu"))
    env = {}
    if libraries := os.environ.get("EDGE_INTEL_NPU_LIBRARY_PATH"):
        env["LD_LIBRARY_PATH"] = libraries
    return dict(program=binary, args=[], env=env)


def probe():
    compute = {}
    command = worker()
    for row in inventory():
        if row["driver"] != "intel_vpu":
            continue
        queue = dict(ready=False, memory_domains=["cpu:0"], features=["npu", "intel_vpu"],
                     pci_id=row["vendor"] + ":" + row["device"])
        compute["npu:" + row["pci"]] = queue
        if row["open"] != "ok":
            queue["reason"] = f"{row['node']}: {row['open']}"
            continue
        try:
            result = subprocess.run([command["program"], "--probe", row["pci"]], check=True,
                                    capture_output=True, text=True, timeout=10,
                                    env=os.environ | command["env"])
            info = json.loads(result.stdout)
        except subprocess.CalledProcessError as error:
            queue["reason"] = error.stderr.strip() or str(error)
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            queue["reason"] = str(error)
        else:
            queue.update(ready=True, **info)
            queue["features"].append("native-graph-v1")
    return dict(domains={}, compute=compute)


def plans(folder, args, queues, root):
    manifest = folder / "intel-npu.json"
    if not manifest.exists():
        return None
    spec = json.loads(manifest.read_text())
    if spec["version"] != 1:
        raise ValueError("unsupported Intel NPU manifest version")
    model = spec.get("model", folder.name)
    blob = (folder / spec["blob"]).resolve(strict=True)
    minimum = tuple(int(v) for v in spec["min_graph_version"].split("."))
    if len(minimum) != 2 or minimum[0] != 1:
        raise ValueError("requires a major.minor v1 graph extension version")
    if not spec["ports"]:
        raise ValueError("artifact must declare its named tensor ports")
    candidates = []
    for device, queue in queues.items():
        if queue["pci_id"] not in spec["pci_ids"]:
            continue
        if tuple(map(int, queue["graph_version"].split("."))) < minimum:
            continue
        plan = dict(id=f"{model}@{device}", model=model, tasks=spec["tasks"], compute=[device],
                    plugin=PLUGIN_ID, requires={device: ["native-graph-v1"]},
                    options=dict(blob=str(blob), sha256=spec["sha256"], ports=spec["ports"],
                                 min_graph_version=list(minimum), pci_id=queue["pci_id"]))
        for field in ("resident_mib", "session_mib", "work_mib"):
            amount = spec[field]
            if type(amount) != int or amount < 0:
                raise ValueError(f"{field} must be a nonnegative MiB budget")
            plan[field] = {"cpu:0": amount}
        candidates.append(plan)
    if not candidates:
        raise ValueError(f"artifact requires PCI ID in {spec['pci_ids']} and graph extension "
                         f">= {spec['min_graph_version']}")
    return {PLUGIN_ID: worker()}, candidates
