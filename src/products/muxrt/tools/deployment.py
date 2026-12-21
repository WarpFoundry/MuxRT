"""Resolve the user's model placement before emitting runnable device plans."""

import json
from urllib.parse import quote


def python_plugin_name(name, interpreter):
    return f"{name}@python={quote(interpreter, safe='')}"


def read_deployment(path, roots):
    if path is None:
        return [(root, {}) for root in roots], False, None, None, None
    data = json.loads(path.read_text())
    if (
        not isinstance(data, dict)
        or set(data) - {"models", "offline", "step_slice_ms", "scheduler", "direct_stream"}
        or type(data.get("offline", False)) is not bool
        or "models" not in data
        or not isinstance(data["models"], list)
    ):
        raise ValueError("deployment requires a models array")
    scheduler = data.get("scheduler")
    if scheduler is not None and scheduler not in ("interactive", "interactive-resident", "interactive-measured", "round-robin"):
        raise ValueError("unknown deployment scheduler")
    slice_ms = data.get("step_slice_ms")
    if slice_ms is not None and (type(slice_ms) is not int or not 0 < slice_ms < 2**64):
        raise ValueError("step_slice_ms must be a positive uint64")
    models = []
    seen = set()
    for row in data["models"]:
        if not isinstance(row, dict):
            raise ValueError("expected a model deployment object")
        common = {"profile", "device", "max_sessions", "outside_pool_mib", "prewarm", "worker_cpus", "worker_python"}
        if "release_index" in row:
            if "model" not in row or row.keys() - common - {
                "model",
                "release_index",
                "task",
                "min_context",
                "revision",
                "quality",
                "fallback_package",
                "fallback_python",
            }:
                raise ValueError("invalid cloud deployment fields")
            folder = None
            identity = row["model"]
            if "fallback_package" in row:
                row["fallback_package"] = (
                    path.parent / row["fallback_package"]
                ).resolve()
            if "fallback_python" in row:
                if "fallback_package" not in row:
                    raise ValueError("fallback_python requires fallback_package")
                row["fallback_python"] = str(
                    (path.parent / row["fallback_python"]).absolute()
                )
            if "min_context" in row and (
                type(row["min_context"]) is not int or row["min_context"] < 1
            ):
                raise ValueError("min_context must be positive")
        else:
            if "path" not in row or row.keys() - common - {"path"}:
                raise ValueError("invalid model deployment fields")
            folder = (path.parent / row["path"]).resolve()
            identity = folder
        if "worker_python" in row:
            executable = row["worker_python"]
            if not isinstance(executable, str) or not executable.strip():
                raise ValueError("worker_python must be a nonempty interpreter path")
            # Keep a venv interpreter's symlink. Resolving it can select the base environment.
            row["worker_python"] = str((path.parent / executable).absolute())
        if "profile" in row and (not isinstance(row["profile"], str) or not row["profile"].strip()):
            raise ValueError(f"invalid profile for {identity}")
        device = row.get("device", "gpu")
        if not isinstance(device, str):
            raise ValueError(f"invalid device for {identity}")
        placement = (identity, device, row.get("profile"))
        if placement in seen:
            raise ValueError(f"duplicate model deployment {placement}")
        seen.add(placement)
        if "prewarm" in row and type(row["prewarm"]) is not bool:
            raise ValueError(f"invalid prewarm for {identity}")
        if "worker_cpus" in row and (
            not isinstance(row["worker_cpus"], list)
            or any(type(cpu) is not int or not 0 <= cpu < 2**32 for cpu in row["worker_cpus"])
        ):
            raise ValueError(f"worker_cpus must be a list of CPU IDs for {identity}")
        for key in ("max_sessions", "outside_pool_mib"):
            if key in row and (
                type(row[key]) is not int
                or row[key] < (1 if key == "max_sessions" else 0)
            ):
                raise ValueError(f"invalid {key} for {identity}")
        models.append((folder, row))
    if roots:
        raise ValueError("give model paths in --deployment or as positional arguments")
    stream = data.get("direct_stream")
    if stream is not None and (not isinstance(stream, dict) or set(stream) != {"turns", "cpu_placement"}
            or type(stream["turns"]) is not int or not 1 <= stream["turns"] <= 16
            or stream["cpu_placement"] not in ("inherit", "compact", "pair")):
        raise ValueError("invalid direct stream profile")
    return models, data.get("offline", False), slice_ms, scheduler, stream


def accelerator_class(queue_id, queues):
    # The original queue namespaces already identify the accelerator.
    if queue_id.startswith("cuda:"):
        return "gpu"
    if queue_id.startswith("npu:"):
        return "npu"
    return queues.get(queue_id, {}).get("device_class")


def placement_ids(target, ids, queues):
    """Return the eligible single-device routes before a local package binds its targets."""
    if target in ("gpu", "npu"):
        return {name for name in ids if accelerator_class(name, queues) == target}
    if isinstance(target, str) and accelerator_class(target, queues) in ("gpu", "npu"):
        return {target} if target in ids else set()
    raise ValueError(f"unsupported placement {target!r}; use gpu, npu or a registered accelerator queue ID")


def select(candidates, row, queues=None):
    if "profile" in row:
        candidates = [p for p in candidates if p.get("profile") == row["profile"]]
    else:
        candidates = [p for p in candidates if not (p.get("profile") and
                      "speculative_decoding" in p.get("options", {}))]
    ids = {p["compute"][0] for p in candidates if len(p["compute"]) == 1}
    eligible = placement_ids(row.get("device", "gpu"), ids, queues or {})
    return [p for p in candidates if len(p["compute"]) == 1 and p["compute"][0] in eligible]


def fix_capacity(plan, row):
    concurrent = max(
        1,
        plan.get("decode_batch", 1),
        *plan.get("batch", {}).values(),
        *plan.get("step_batch", {}).values(),
    )
    plan["max_sessions"] = row.get("max_sessions", plan.get("max_sessions", concurrent))
    package_headroom = (plan.get("fixed_memory") or {}).get("outside_pool_mib", 192)
    plan["fixed_memory"] = {"outside_pool_mib": row.get("outside_pool_mib", package_headroom)}
