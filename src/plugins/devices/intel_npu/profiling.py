"""Calibrate shared-host graph budgets using the driver context that owns each allocation."""

import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

MIB = 1 << 20
HOST = "cpu:0"


def measure(spec, plan, command):
    from plugins.devices.host.device_plugin import available_memory

    from .port_types import resident_storage

    graph = dict(spec)
    graph.pop("memory_profile_target", None)
    if graph["blob"].startswith("@release/"):
        item = plan["release"][graph["blob"].removeprefix("@release/")]
        graph["blob"] = item["source"]
    size = sum(resident_storage([(graph["blob"], graph["ports"])]).values())
    if size > available_memory()[HOST] * MIB:
        raise ValueError(f"insufficient host memory to profile {spec['blob']}")
    bdf = plan["compute"][0].removeprefix("npu:")
    args = [command["program"], *command.get("args", []), "--profile-graph", bdf]
    if "graphs" in plan["options"]:
        args = [command["program"], __file__, plan["options"]["library"], bdf]
    proc = subprocess.run(
        args,
        input=json.dumps(graph),
        text=True,
        capture_output=True,
        env=os.environ | command.get("env", {}),
        check=False,
        timeout=max(1, plan["options"].get("worker_timeout_ms", 300_000)) / 1000,
    )
    if proc.returncode:
        raise ValueError(
            f"NPU profiling failed for {plan['id']} ({spec['blob']}): {proc.stderr.strip()}"
        )
    result = json.loads(proc.stdout)
    if result["queue"] != plan["compute"][0]:
        raise ValueError(f"NPU profile queue {result['queue']} differs from plan queue {plan['compute'][0]}")
    if result["sha256"] != spec["sha256"] or result["ports"] != spec["ports"]:
        raise ValueError("NPU profiling receipt disagrees with the declared graph")
    return result


def graph_cost(report):
    samples = report["context_ddr_bytes"]
    storage = report["npu_graph_storage"]

    # Ports belong to the Level Zero context, while Graph keeps its input binary on the host.
    def host_bytes(context):
        return storage["blob_bytes"] + max(context, storage["port_bytes"])

    held = host_bytes(max(samples["ready"], samples["after_forward"]))
    sampled_max = host_bytes(max(samples.values()))
    return held, sampled_max - held


def calibrate(plan, deployment_worker, native, margin):
    options = plan["options"]
    program = str(deployment_worker["program"])
    if "blob" in options and program.startswith("@release/"):
        from plugin_sdk.controller import native_request

        # Run the release executable alongside its own libraries and graph files.
        # Local catalog sources are absolute. A configured shared cache is also honored.
        with TemporaryDirectory() as root:
            prepared = native_request("materialize-worker", dict(plan=plan, worker=deployment_worker, root=root))
            _calibrate(plan, prepared["worker"], prepared["options"], margin)
            options["npu_memory_profile"]["worker_sha256"] = plan["release"][program.removeprefix("@release/")]["sha256"]
        return
    if "graphs" not in options and not (
        "blob" in options and Path(deployment_worker["program"]) == Path(native["program"])
    ):
        raise ValueError(f"NPU context profiling requires a compatible graph plan: {plan['id']}")
    return _calibrate(plan, deployment_worker, options, margin)


def _calibrate(plan, deployment_worker, launch_options, margin):
    options = plan["options"]
    base = options.get("graphs", {"1": options})
    launch_base = launch_options.get("graphs", {"1": launch_options})
    wide = options.get("batch_graphs", {})

    def padded(size):
        return (size * (100 + margin) + 100 * MIB - 1) // (100 * MIB)

    # Equal artifacts can share a measurement. Independent loaded contexts each need capacity.
    measurements = {}

    def cost(spec, probe_spec):
        digest = spec["sha256"]
        if digest not in measurements:
            measurements[digest] = measure(probe_spec, plan, deployment_worker)
        elif spec["ports"] != measurements[digest]["ports"]:
            raise ValueError("conflicting port layouts for the same NPU graph")
        report = measurements[digest]
        spec["memory_profile_target"] = {
            k: report[k] for k in ("queue", "driver_version", "graph_version")
        }
        return graph_cost(report)

    held = startup_extra = 0
    for key, spec in base.items():
        size, extra = cost(spec, launch_base[key])
        held += size
        startup_extra = max(startup_extra, extra)
    grants = plan.get("batch_resident_mib", {})
    work = plan["work_mib"]
    single = dict((plan.get("batch_work_mib") or [work])[0])
    for key, spec in wide.items():
        size, extra = cost(spec, launch_options["batch_graphs"][key])
        if key in grants:
            grants[key][HOST] = max(grants[key][HOST], padded(size))
        else:
            held += size
        if not options.get("deferred_graph_bytes"):
            startup_extra = max(startup_extra, extra)
        elif extra:
            # Widths without a row use the plan ceiling; retain monotonic width bounds.
            for width, row in enumerate(plan.get("batch_work_mib", []), start=1):
                row.setdefault(HOST, 0)
                if width >= int(key):
                    row[HOST] = max(row[HOST], padded(extra))
            work[HOST] = max(work.get(HOST, 0), padded(extra))

    if startup_extra:
        load = plan.get("load_work_mib") or dict(single)
        load[HOST] = max(load.get(HOST, 0), padded(startup_extra))
        plan["load_work_mib"] = load

    plan["resident_mib"][HOST] = max(plan["resident_mib"].get(HOST, 0), padded(held))
    options["npu_memory_profile"] = {
        "queue": plan["compute"][0],
        "margin_percent": margin,
        "base_graph_bytes": held,
        "graphs": {
            digest: {k: v for k, v in report.items() if k != "ports"}
            for digest, report in measurements.items()
        },
    }


if __name__ == "__main__":
    library, bdf = sys.argv[1:]
    lib = ctypes.CDLL(library)
    entry = getattr(lib, "muxrt_graph_profile", None) or lib.edge_graph_profile
    entry.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p)]
    entry.restype = ctypes.c_char_p
    output = ctypes.c_char_p()
    error = entry(bdf.encode(), sys.stdin.buffer.read(), ctypes.byref(output))
    if error:
        sys.exit(error.decode())
    print(output.value.decode())
