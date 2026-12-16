"""Construct device plans from a model's declarative ABI, without importing its code."""

from urllib.parse import quote

from runtime.device_plugins import memory_backing
from runtime.plugin_contract import IncompatibleTarget
from runtime.checkpoint_contract import checkpoint_codec

from .device_binding import bind_device
from .plugins import configure_plugins
from .stage_placement import check_stage_placement, specialize_stages
from .worker_launch import resolve_worker
from .release import read_package
from .resources import budget as budget, resource_envelope, valid_pointer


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


def program_source(source, release, plan):
    """Check a target's program source and pin its graph to the release file and digest.

    The host builds or reuses a device program from it at worker launch and falls back to the
    generic worker when it cannot; the declaration itself never reaches the worker.
    """
    source = source if isinstance(source, dict) else {}
    fmt = source.get("format")
    if not isinstance(fmt, str) or not fmt.strip():
        raise ValueError("format must be a nonempty string")
    role = source.get("graph")
    if not isinstance(role, str):
        raise ValueError("graph must name a release file")
    digest = release.get(role, {}).get("sha256")
    if not isinstance(digest, str):
        raise ValueError(f"graph {role} is not a file of the target release")
    buckets = source.get("buckets")
    if not isinstance(buckets, list) or not buckets or any(
        type(n) is not int or not 0 < n < 1 << 32 for n in buckets
    ):
        raise ValueError("buckets must be a nonempty list of positive uint32")
    budget = {}
    limits = source.get("budget")
    limits = limits if isinstance(limits, dict) else {}
    for key in ("seconds", "memory_mib"):
        value = limits.get(key)
        if type(value) is not int or not 0 < value < 1 << 64:
            raise ValueError(f"budget.{key} must be a positive integer")
        budget[key] = value
    if plan.get("state_spec") is None:
        raise ValueError("a program source needs the target state_spec")
    return {
        "format": fmt, "graph": f"@release/{role}", "digest": f"sha256:{digest}",
        "buckets": buckets, "budget": budget,
    }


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

    plan.update(resource_envelope(
        target, model=model, tasks=tasks, device=device,
        memory_domains=queue["memory_domains"], batch_resident=binding.batch_resident_mib,
    ))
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

    if "worker_timeout_ms" in target:
        timeout = target["worker_timeout_ms"]
        if type(timeout) is not int or not 0 < timeout < 1 << 64:
            raise ValueError(f"{model}: worker_timeout_ms must be a positive uint64")
        plan["options"]["worker_timeout_ms"] = timeout
    if "program_source" in target:
        try:
            plan["options"]["program_source"] = program_source(target["program_source"], release, plan)
        except ValueError as error:
            raise ValueError(f"{model}: invalid program_source: {error}") from None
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
    return describe_release(args, queues, root, binders, *read_package(folder),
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
                    config = specialize_stages(config, queue)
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
