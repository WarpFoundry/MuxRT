"""Construct device plans from a model's declarative ABI, without importing its code."""

import ast
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import quote

from runtime.extension import IncompatibleTarget
from runtime.session_checkpoint import PackageCheckpoint

ENTRY = "muxrt_model.py"
MANIFEST = "muxrt_model.json"


def package_file(folder):
    # An explicit deployment manifest takes precedence over an embedded declaration.
    for name in (MANIFEST, "edge_model.json", ENTRY, "edge_model.py"):
        if (folder / name).is_file():
            return name
    return None


def parse_entrypoint(entry):
    module, sep, factory = entry.partition(":") if isinstance(entry, str) else ("", "", "")
    if not sep or not factory.isidentifier() or not all(
        part.isidentifier() for part in module.split(".")
    ):
        raise ValueError("entrypoint must name a Python module and factory as module:function")
    return module, factory


def release_entrypoint(value, release, role):
    module, symbol = parse_entrypoint(value)
    path = module.replace(".", "/")
    if not any(name in release for name in (path + ".py", path + "/__init__.py")):
        raise ValueError(f"{role} module {module} is missing from target files")
    return module, symbol


def definition(source):
    for node in ast.parse(source, filename=ENTRY).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in ("MUXRT_MODEL", "EDGE_MODEL") for t in node.targets
        ):
            spec = ast.literal_eval(node.value)
            if spec["abi"] != 1:
                raise ValueError("unsupported MUXRT_MODEL ABI")
            return spec
    raise ValueError(f"{ENTRY} must declare a MUXRT_MODEL dictionary literal")


def _file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def artifacts(folder, declaration, filenames, source):
    objects = {}
    shards = []
    for name in [declaration, *filenames]:
        path = Path(name)
        if (
            not path.parts
            or path.is_absolute()
            or ".." in path.parts
            or str(path) != name
            or name in objects
        ):
            raise ValueError(f"invalid package file {name!r}")
        item = folder / path
        obj = objects[name] = {"source": str(item)}
        if name == declaration:
            obj["sha256"] = hashlib.sha256(source).hexdigest()
        elif item.stat().st_size >= 8 << 20:
            shards.append((name, item))
        else:
            obj["sha256"] = _file_sha256(item)
    if len(shards) > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(4, len(shards))) as workers:
            digests = workers.map(_file_sha256, (path for _, path in shards))
            for (name, _), digest in zip(shards, digests):
                objects[name]["sha256"] = digest
    elif shards:
        name, item = shards[0]
        objects[name]["sha256"] = _file_sha256(item)
    return objects, release_revision(objects)


def release_revision(objects):
    # Content identity survives moving an identical package to another directory.
    hashes = {name: item["sha256"] for name, item in objects.items()}
    revision = hashlib.sha256(
        json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return revision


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
    input_equals = dict(target.get("input_equals", {}))
    optional = target.get("input_optional", [])
    if not isinstance(optional, list) or not set(optional) <= input_equals.keys():
        raise ValueError("input_optional must list paths declared in input_equals")
    optional = set(optional)
    worker = None
    options = {}
    batch_resident = target.get("batch_resident_mib")
    if "provider_options" in target:
        bind = binders.get(queue["provider"])
        if bind is None:
            raise ValueError("device provider does not implement bind_package")
        binding = bind(dict(queue, id=device), target, release)
        if len(binding) == 3:
            worker, command, options = binding
        else:
            worker, command, options, required_inputs, *extra = binding
            device_optional = set(extra[0]) if extra else set()
            if len(extra) == 2:
                batch_resident = extra[1]
            if len(extra) > 2 or not device_optional <= required_inputs.keys():
                raise ValueError("invalid optional device input constraints")
            for path, expected in required_inputs.items():
                if path in input_equals and json.dumps(
                    input_equals[path], sort_keys=True
                ) != json.dumps(expected, sort_keys=True):
                    raise ValueError(
                        f"target input constraint conflicts with device at {path}"
                    )
                if path not in device_optional:
                    optional.discard(path)
                elif path not in input_equals:
                    optional.add(path)
                input_equals[path] = expected
    if "python_worker" in target and (
        "entrypoint" in target or "native_worker" in target or "provider_options" in target
    ):
        raise ValueError("python_worker requires its own process entrypoint")
    if "entrypoint" in target and (worker is not None or "native_worker" in target):
        raise ValueError("a Python entrypoint requires the Python package worker")
    if any(role in target for role in ("task_runner", "speculative_decoding")) and (
        worker is not None or "native_worker" in target or "python_worker" in target
    ):
        raise ValueError("Python adapter entrypoints require the Python model package worker")
    if "stage_entrypoints" in target and (worker is not None or "native_worker" in target):
        raise ValueError("Python stage entrypoints require a Python worker")
    if "native_worker" in target:
        program = target["native_worker"]
        if not isinstance(program, str) or program == declaration or program not in release:
            raise ValueError("native_worker must name an executable in the target files")
        release = dict(release)
        release[program] = dict(release[program], executable=True)
        # Device-specific bindings may also supply graph ports, loader arguments and libraries.
        launch = command if worker is not None else {}
        env = {**queue.get("worker_env", {}), **launch.get("env", {})}
        command = dict(launch, program=f"@release/{program}", env=env)
        worker = (f"muxrt-native-v1@{revision}@{candidate}" if "provider_options" in target
                  else f"muxrt-native-v1@{device}@{quote(program, safe='')}")
        options = dict(options, entry=f"@release/{declaration}")
    elif "python_worker" in target:
        entry = target["python_worker"]
        if not isinstance(entry, str) or entry == declaration or entry not in release:
            raise ValueError("python_worker must name a script in the target release")
        worker = f"muxrt-python-abi-v1@{revision}@{candidate}"
        command = {
            "program": args.python,
            "args": [str(root / "src/runtime/abi_worker.py"), f"@release/{entry}"],
            "profile_identity_args": [str(root / "src/runtime/python_identity.py")],
            "env": queue.get("worker_env", {}),
        }
        options = target.get("worker_options", {})
        if not isinstance(options, dict):
            raise ValueError("worker_options must be a JSON object")
    elif worker is None:
        worker = f"muxrt-model-v1@{device}"
        command = {
            "program": args.python,
            "args": [str(root / "src/runtime/package_worker.py")],
            "profile_identity_args": [str(root / "src/runtime/python_identity.py")],
            "env": queue.get("worker_env", {}),
        }
        options = dict(options, entry=f"@release/{declaration}")
        if "entrypoint" in target or declaration.endswith(".json"):
            module, factory = release_entrypoint(
                target.get("entrypoint", spec.get("entrypoint", "")), release, "entrypoint"
            )
            options.update(package_module=module, package_factory=factory)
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

    if "worker_options" in target and "python_worker" not in target:
        raise ValueError("worker_options requires python_worker")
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

    if "plugin_warmups" in target:
        probes = target["plugin_warmups"]
        if not isinstance(probes, dict) or any(not name.strip() for name in probes):
            raise ValueError("plugin_warmups requires an object keyed by plugin ID")
        plan["plugin_warmups"] = probes
    for role in ("task_runner", "speculative_decoding"):
        if role not in target:
            continue
        plugin = target[role]
        if not isinstance(plugin, dict) or plugin.get("source", "package") not in ("package", "installed"):
            raise ValueError(f"{role} requires a package or installed entrypoint")
        if plugin.get("source", "package") == "installed":
            parse_entrypoint(plugin.get("entrypoint"))
        else:
            release_entrypoint(plugin.get("entrypoint", ""), release, role)
        if not isinstance(plugin.get("options", {}), dict):
            raise ValueError(f"{role} options must be an object")
        if role == "speculative_decoding" and role not in plan.get("plugin_warmups", {}):
            raise ValueError("speculative_decoding requires a registered startup probe")
        plan["options"][role] = plugin
    if "stage_entrypoints" in target:
        entries = target["stage_entrypoints"]
        providers = target.get("stage_composition", {}).get("providers", {})
        if not isinstance(entries, dict) or not entries.keys() <= providers.keys():
            raise ValueError("stage_entrypoints must map declared stage provider IDs to release entrypoints")
        for provider, entrypoint in entries.items():
            release_entrypoint(entrypoint, release, f"stage provider {provider}")
        plan["options"]["stage_entrypoints"] = entries
    if "stage_composition" in target:
        plan["stage_composition"] = target["stage_composition"]
    if "execution_tiers" in target:
        plan["execution_tiers"] = target["execution_tiers"]
    if "memory_profile" in target:
        plan["memory_profile"] = target["memory_profile"]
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
        plan["options"]["input_snapshot_codec"] = PackageCheckpoint.codec(
            plan, target.get("checkpoint_format"), target.get("checkpoint_compatibility")
        )
    if input_equals:
        for path in input_equals:
            if not valid_pointer(path):
                raise ValueError(f"invalid input JSON pointer {path!r}")
        plan["input_equals"] = input_equals
        if optional:
            plan["input_optional"] = sorted(optional)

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


def describe_targets(folder, args, queues, root, binders, *, selected_profile=None):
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
                            selected_profile=selected_profile)


def same_stage_contract(required, offered):
    return (required["name"] == offered["name"] and required["version"] == offered["version"]
            and required.get("attributes", {}) == offered.get("attributes", {}))


def check_stage_placement(composition, device):
    # An unselected provider does not constrain placement. Native validation
    # still checks the complete ABI declaration before any worker starts.
    for stage, slots in composition["stages"].items():
        for slot, requirement in slots.items():
            location = f"{stage}.{slot}"
            provider = requirement.get("provider")
            if provider is None:
                if requirement.get("optional", False):
                    continue
                raise IncompatibleTarget(f"{location}: missing required provider")
            selected = composition["providers"].get(provider)
            if selected is None:
                raise IncompatibleTarget(f"{location}: unknown provider {provider}")
            needed, offered = requirement["requires"], selected["offers"]
            if not same_stage_contract(needed, offered):
                raise IncompatibleTarget(f"{location}: incompatible contract for {provider}")
            supported = selected["devices"]
            if device not in supported and device.partition(":")[0] not in supported:
                raise IncompatibleTarget(
                    f"{location}: provider {provider} cannot execute on {device}"
                )
            for peer_stage, slots_needed in selected.get("requires_slots", {}).items():
                for peer_slot, contract in slots_needed.items():
                    peer = composition["stages"].get(peer_stage, {}).get(peer_slot)
                    if not peer or peer.get("provider") is None or not same_stage_contract(contract, peer["requires"]):
                        raise IncompatibleTarget(
                            f"{location}: provider {provider} requires bound slot {peer_stage}.{peer_slot} with contract {contract}"
                        )


def describe_release(args, queues, root, binders, spec, model, release, revision, declaration, *, skip_mismatches=False, selected_profile=None):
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
                    check_stage_placement(config["stage_composition"], device)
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
