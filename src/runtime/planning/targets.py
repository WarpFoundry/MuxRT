"""Construct device plans from a model's declarative ABI, without importing its code."""

import json
import re
from urllib.parse import quote

from runtime.device_plugins import memory_backing
from runtime.plugin_contract import IncompatibleTarget
from runtime.checkpoint_contract import checkpoint_codec

from .device_binding import bind_device
from .plugins import configure_plugins
from .stage_placement import check_stage_placement
from .worker_launch import resolve_worker
from .release import artifacts, definition, package_file


def budget(declared, device, domains):
    amounts = {}
    for domain, mib in declared.items():
        domain = device if domain == "$device" else domain
        if (
            domain not in domains
            or domain in amounts
            or type(mib) is not int
            or mib < 0
        ):
            raise ValueError(f"invalid MiB budget for {domain} on {device}")
        amounts[domain] = mib
    return amounts


def target_profiles(target):
    if isinstance(target, dict):
        yield None, target
        return
    if not isinstance(target, list) or not target:
        raise ValueError(
            "expected a device target or a nonempty list of named profiles"
        )
    names = set()
    for item in target:
        name = item.get("profile") if isinstance(item, dict) else None
        if not isinstance(name, str) or not name or name in names:
            raise ValueError(f"missing or duplicate deployment profile {name!r}")
        names.add(name)
        yield name, item


def valid_pointer(path):
    return isinstance(path, str) and re.fullmatch(r"(?:/(?:[^~/]|~[01])*)*", path) is not None


def build_target(
    args,
    root,
    binders,
    spec,
    model,
    release,
    revision,
    device,
    queue,
    candidate,
    profile,
    target,
    declaration,
):
    tasks = target.get("tasks", spec["tasks"])
    if (
        not isinstance(tasks, list)
        or not tasks
        or any(task not in spec["tasks"] for task in tasks)
    ):
        raise ValueError(
            f"{model}: target tasks must be a nonempty subset of package tasks"
        )
    tags = target.get("requires", [])
    if "files" in target:
        needed = target["files"]
        if not isinstance(needed, list) or any(name not in release for name in needed):
            raise ValueError("target files must be a subset of the package release")
        release = {name: release[name] for name in [declaration, *needed]}
    binding = bind_device(binders, device, queue, target, release)
    worker, command, options, release = resolve_worker(
        target, binding, args=args, root=root,
        default_entrypoint=spec.get("entrypoint", ""), release=release,
        declaration=declaration, revision=revision, device=device, candidate=candidate,
        environment=queue.get("worker_env", {}),
    )
    plan = {
        "id": f"{model}@{revision}@{candidate}",
        "model": model,
        "plugin": worker,
        "tasks": tasks,
        "compute": [device],
        "requires": {device: tags},
        "release": release,
        "options": dict(options, revision=revision),
    }

    if "outside_pool_mib" in target:
        headroom = target["outside_pool_mib"]
        if type(headroom) is not int or not 0 <= headroom < 1 << 64:
            raise ValueError("outside_pool_mib must be a nonnegative integer in MiB")
        plan["fixed_memory"] = {"outside_pool_mib": headroom}
    for field in ("context", "chunk", "decode_batch"):
        if field in target:
            limit = target[field]
            if type(limit) is not int or limit < 1:
                raise ValueError(f"{field} must be a positive integer")
            plan[field] = limit

    if "execution_tiers" in target:
        plan["execution_tiers"] = target["execution_tiers"]
    if "memory_profile" in target:
        plan["memory_profile"] = target["memory_profile"]
    configure_plugins(plan, target, release)
    if target.get("warmup") is not None:
        plan["warmup"] = target["warmup"]
    if profile is not None:
        plan["profile"] = profile
    if "input_snapshot_codec" in target:
        codec = target["input_snapshot_codec"]
        if not isinstance(codec, dict) or any(
            not isinstance(codec.get(key), str) or not codec[key].strip()
            for key in ("snapshot_protocol", "snapshot_group")
        ):
            raise ValueError("input_snapshot_codec requires a snapshot_protocol and a snapshot_group")
        plan["options"]["input_snapshot_codec"] = codec
    elif "checkpoint_format" in target or "checkpoint_compatibility" in target:
        plan["options"]["input_snapshot_codec"] = checkpoint_codec(
            plan, target.get("checkpoint_format"), target.get("checkpoint_compatibility")
        )
    if binding.input_equals:
        for path in binding.input_equals:
            if not valid_pointer(path):
                raise ValueError(f"invalid input JSON pointer {path!r}")
        plan["input_equals"] = binding.input_equals
        if binding.input_optional:
            plan["input_optional"] = sorted(binding.input_optional)

    if "input_max_items" in target:
        bounds = target["input_max_items"]
        if not isinstance(bounds, dict) or not bounds.keys() <= set(tasks):
            raise ValueError("input_max_items must be keyed by supported task")
        for task, arrays in bounds.items():
            if not isinstance(arrays, dict) or any(
                not valid_pointer(path) or type(limit) is not int or not 0 <= limit < 2**64
                for path, limit in arrays.items()
            ):
                raise ValueError(f"invalid input_max_items bounds for {task}")
        plan["input_max_items"] = bounds

    for field in ("resident_mib", "work_mib", "session_mib", "load_work_mib"):
        if field == "load_work_mib" and field not in target:
            continue
        plan[field] = budget(target[field], device, queue["memory_domains"])
    if "lazy_session_domains" in target:
        domains = target["lazy_session_domains"]
        if not isinstance(domains, list):
            raise ValueError("lazy_session_domains must be a list")
        resolved = [device if d == "$device" else d for d in domains]
        if len(set(resolved)) != len(resolved) or any(
            d not in plan["session_mib"] for d in resolved
        ):
            raise ValueError(
                "lazy_session_domains must name distinct session budget domains"
            )
        plan["lazy_session_domains"] = resolved
    if "max_sessions" in target:
        limit = target["max_sessions"]
        if type(limit) is not int or limit < 1:
            raise ValueError("max_sessions must be a positive integer")
        plan["max_sessions"] = limit
    if "cache_growth_mib" in target:
        plan["cache_growth_mib"] = budget(
            target["cache_growth_mib"], device, queue["memory_domains"]
        )
    batch_resident = binding.batch_resident_mib
    if batch_resident is not None:
        if not isinstance(batch_resident, dict):
            raise ValueError("device binding must resolve batch_resident_mib by width")
        plan["batch_resident_mib"] = {
            width: budget(row, device, queue["memory_domains"])
            for width, row in batch_resident.items()
        }
    if "batch_work_mib" in target:
        plan["batch_work_mib"] = [
            budget(row, device, queue["memory_domains"])
            for row in target["batch_work_mib"]
        ]
    if "input_workspace" in target:
        profiles = {}
        single = (plan.get("batch_work_mib") or [plan["work_mib"]])[0]
        for task, rule in target["input_workspace"].items():
            if (
                task not in tasks
                or not valid_pointer(rule["array"])
                or not rule["tiers"]
            ):
                raise ValueError(f"invalid input_workspace for {task}")
            tiers = []
            previous = -1
            for tier in rule["tiers"]:
                limit = tier["max_items"]
                work = budget(tier["work_mib"], device, queue["memory_domains"])
                if (
                    type(limit) is not int
                    or not previous < limit < 2**64
                    or work.keys() != single.keys()
                    or any(n > single[d] for d, n in work.items())
                ):
                    raise ValueError(f"invalid input_workspace tier for {task}")
                tiers.append({"max_items": limit, "work_mib": work})
                previous = limit
            profiles[task] = {"array": rule["array"], "tiers": tiers}
        plan["input_workspace"] = profiles
    if "phase_work_mib" in target:
        plan["phase_work_mib"] = {
            phase: budget(row, device, queue["memory_domains"])
            for phase, row in target["phase_work_mib"].items()
        }
    for field in ("batch", "step_batch"):
        if field in target:
            limits = target[field]
            for task, width in limits.items():
                if task not in tasks or type(width) is not int or width < 1:
                    raise ValueError(f"{model}: invalid {field} width for {task}")
            plan[field] = limits
    if "worker_timeout_ms" in target:
        timeout = target["worker_timeout_ms"]
        if type(timeout) is not int or not 0 < timeout < 1 << 64:
            raise ValueError(f"{model}: worker_timeout_ms must be a positive uint64")
        plan["options"]["worker_timeout_ms"] = timeout
    for field in ("step_ms", "load_ms", "fetch_ms"):
        if field in target:
            value = target[field]
            if type(value) is not int or not 0 <= value < 1 << 64:
                raise ValueError(f"{model}: invalid {field} estimate")
            plan[field] = value
    quality = target.get("quality", spec.get("quality"))
    if quality is not None:
        plan["quality"] = quality
    return worker, command, plan


def describe_targets(folder, args, queues, root, binders, *, selected_profile=None, fixed_queues=()):
    declaration = package_file(folder)
    if declaration is None:
        raise ValueError(f"missing model package declaration in {folder}")
    source = (folder / declaration).read_bytes()
    if declaration.endswith(".json"):
        spec = json.loads(source)
        if spec["abi"] != 1:
            raise ValueError("unsupported model manifest ABI")
    else:
        spec = definition(source)
    if not spec["tasks"] or not spec["targets"]:
        raise ValueError("model package must declare tasks and deployment targets")
    release, revision = artifacts(folder, declaration, spec["files"], source)
    model = spec.get("model", folder.name)
    return describe_release(args, queues, root, binders, spec, model, release, revision, declaration,
                            selected_profile=selected_profile, fixed_queues=fixed_queues)


def describe_release(args, queues, root, binders, spec, model, release, revision, declaration, *, skip_mismatches=False, selected_profile=None, fixed_queues=()):
    workers, plans, rejected = {}, [], {}
    for device, queue in queues.items():
        target = spec["targets"].get(queue["provider"])
        if target is None or not queue["ready"]:
            continue
        for profile, config in target_profiles(target):
            if selected_profile is not None and profile != selected_profile:
                continue
            candidate = (
                device
                if profile is None
                else f"{device}@profile={quote(profile, safe='')}"
            )
            if not set(config.get("requires", [])) <= set(queue.get("features", [])):
                continue
            try:
                if "stage_composition" in config:
                    backing = memory_backing(device, queue, device in fixed_queues or "outside_pool_mib" in config)
                    check_stage_placement(config["stage_composition"], device, config.get("plugin_warmups", {}),
                                          backing=backing)
                worker, command, plan = build_target(
                    args,
                    root,
                    binders,
                    spec,
                    model,
                    release,
                    revision,
                    device,
                    queue,
                    candidate,
                    profile,
                    config,
                    declaration,
                )
            except IncompatibleTarget as error:
                if not skip_mismatches:
                    rejected[candidate] = str(error)
                continue
            except Exception as error:
                rejected[candidate] = str(error)
                continue
            if worker in workers and workers[worker] != command:
                raise ValueError(f"conflicting worker definition {worker}")
            workers[worker] = command
            plans.append(plan)
    return workers, plans, rejected, spec["targets"].keys()


def describe(folder, args, queues, root):
    """Return the worker/plan pair used by standalone ABI 1 catalog clients."""
    workers, plans, _, _ = describe_targets(folder, args, queues, root, {})
    return workers, plans
