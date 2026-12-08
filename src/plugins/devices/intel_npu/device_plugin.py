"""Bind Intel native graph artifacts to compatible NPU queues and shared host memory."""
import json
import os
from pathlib import Path
import subprocess
import sys

from plugin_sdk.extension import IncompatibleTarget
from .inventory import inventory
from .port_types import resident_storage

PLUGIN_ID = "intel-npu"
DEVICE_ABI = 1
ROOT = Path(__file__).resolve().parents[4]


def setting(suffix, default=None):
    return os.environ.get("MUXRT_" + suffix, os.environ.get("EDGE_" + suffix, default))


def worker():
    binary = setting("INTEL_NPU_WORKER", str(ROOT / "build/muxrt_npu"))
    env = {}
    if libraries := setting("INTEL_NPU_LIBRARY_PATH"):
        env["LD_LIBRARY_PATH"] = libraries
    return dict(program=binary, args=[], env=env)


def probe():
    compute = {}
    command = worker()
    for row in inventory():
        if row["driver"] != "intel_vpu":
            continue
        queue = dict(device_class="npu", ready=False, worker_env=command["env"], memory_domains=["cpu:0"], features=["npu", "intel_vpu"],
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
    return dict(domains={}, compute=compute, compute_probe={
        "program": sys.executable,
        "args": [str(Path(__file__).with_name("inventory.py")), command["program"]],
        "env": command["env"],
    })


def minimum_version(spec):
    minimum = tuple(int(v) for v in spec["min_graph_version"].split("."))
    if len(minimum) != 2 or minimum[0] != 1:
        raise ValueError("requires a major.minor v1 graph extension version")
    if not spec["ports"]:
        raise ValueError("artifact must declare its named tensor ports")
    return minimum


def graph_options(spec, queue, minimum, blob, digest):
    version = tuple(map(int, queue["graph_version"].split(".")))
    if queue["pci_id"] not in spec["pci_ids"] or version[0] != minimum[0] or version < minimum:
        raise IncompatibleTarget(f"requires PCI ID in {spec['pci_ids']} and graph extension >= {spec['min_graph_version']} within major {minimum[0]}")
    return dict(blob=blob, sha256=digest, ports=spec["ports"],
                min_graph_version=list(minimum), pci_id=queue["pci_id"])


def input_constraints(ports):
    equals, optional = {}, []
    for name, port in ports.items():
        if port["direction"] == "input":
            path = "/tensors/" + name.replace("~", "~0").replace("/", "~1")
            equals[path + "/shape"] = port["shape"]
            equals[path + "/dtype"] = port["dtype"]
            if port["dtype"] == "fp32":
                optional.append(path + "/dtype")
    return equals, optional


def package_graph(spec, queue, release):
    name = spec["blob"]
    if name not in release:
        raise ValueError(f"graph {name} must be declared in package files")
    return graph_options(spec, queue, minimum_version(spec), f"@release/{name}", release[name]["sha256"])


def bind_package(queue, target, release):
    spec = target["provider_options"]
    if "graphs" in spec:
        graphs = spec["graphs"]
        if not isinstance(graphs, dict) or not graphs or "blob" in spec or "batch_graphs" in spec:
            raise ValueError("expected a nonempty map of model-callable graphs")
        library = Path(setting("INTEL_NPU_GRAPH_LIBRARY", ROOT / "build/muxrt_npu.so")).resolve()
        if not library.is_file():
            raise ValueError(f"missing model-callable graph library: {library}")
        options = {
            "package_context": str(Path(__file__).with_name("graph_context.py")),
            "library": str(library),
            "graphs": {key: package_graph(graph, queue, release) for key, graph in graphs.items()},
        }
        resident_storage(((release[g["blob"]].get("size", release[g["blob"]]["source"]), g["ports"]) for g in graphs.values()),
                         target["resident_mib"].get("cpu:0", 0))
        return None, None, options
    if any(width > 1 for width in target.get("step_batch", {}).values()):
        raise ValueError("single graph execution has no batched session steps")
    options = package_graph(spec, queue, release)
    variants = spec.get("batch_graphs", {})
    maximum = max(target.get("batch", {}).values(), default=1)
    if not isinstance(variants, dict) or len(variants) != maximum - 1:
        raise ValueError("declare a batch graph for each dispatch width from 2 to the maximum")
    def graph_bytes(graph, limit=None):
        return sum(resident_storage([(release[graph["blob"]].get("size", release[graph["blob"]]["source"]), graph["ports"])], limit).values())

    base_mib = target["resident_mib"].get("cpu:0", 0)
    base_bytes = graph_bytes(spec, base_mib)
    wide_bytes = {}
    for width in range(2, maximum + 1):
        graph = variants.get(str(width))
        if not graph:
            raise ValueError(f"missing NPU graph for batch width {width}")
        expected = {}
        for name, port in spec["ports"].items():
            if port["shape"][:1] != [1]:
                raise ValueError("independently batched graph ports require a leading sample dimension of one")
            expected[name] = dict(port, shape=[width, *port["shape"][1:]])
        if graph["ports"] != expected:
            raise ValueError(f"NPU graph for batch width {width} has incompatible ports")
        options.setdefault("batch_graphs", {})[str(width)] = package_graph(graph, queue, release)
        wide_bytes[str(width)] = graph_bytes(graph)

    total = base_bytes + sum(wide_bytes.values())
    grants = target.get("batch_resident_mib")
    result = (PLUGIN_ID, worker(), options, *input_constraints(options["ports"]))
    if not variants:
        if grants:
            raise ValueError("resident grants require NPU batch graphs")
        return result
    if grants is None and total <= base_mib << 20:
        options["deferred_graph_bytes"] = total
        return result

    options["deferred_graph_bytes"] = base_bytes
    if grants is None or grants == "auto":
        budgets = {k: {"cpu:0": (size + (1 << 20) - 1) >> 20} for k, size in wide_bytes.items()}
        return (*result, budgets)
    if not isinstance(grants, dict) or set(grants) != set(variants):
        raise ValueError("declare resident grants for each NPU batch graph")
    for width, row in grants.items():
        if not isinstance(row, dict) or set(row) != {"cpu:0"} or type(row["cpu:0"]) is not int or row["cpu:0"] < 1:
            raise ValueError("NPU batch graph requires a positive host resident grant")
        if row["cpu:0"] << 20 < wide_bytes[width]:
            raise ValueError(f"NPU batch graph width {width} exceeds declared resident grant")
    return result


def plans(folder, args, queues, root):
    manifest = folder / "intel-npu.json"
    if not manifest.exists():
        return None
    spec = json.loads(manifest.read_text())
    if spec["version"] != 1:
        raise ValueError("unsupported Intel NPU manifest version")
    model = spec.get("model", folder.name)
    blob = (folder / spec["blob"]).resolve(strict=True)
    minimum = minimum_version(spec)
    resident_storage([(blob, spec["ports"])], spec["resident_mib"])
    candidates = []
    for device, queue in queues.items():
        try:
            options = graph_options(spec, queue, minimum, str(blob), spec["sha256"])
        except ValueError:
            continue
        equals, optional = input_constraints(options["ports"])
        plan = dict(id=f"{model}@{device}", model=model, tasks=spec["tasks"], compute=[device],
                    plugin=PLUGIN_ID, input_equals=equals, input_optional=optional, requires={device: ["native-graph-v1"]}, options=options)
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


def profile_plan(plan, deployment_worker, margin):
    from .profiling import calibrate
    calibrate(plan, deployment_worker, worker(), margin)
