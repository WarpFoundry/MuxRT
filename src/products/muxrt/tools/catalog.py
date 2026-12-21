#!/usr/bin/env python3
"""Build a local deployment catalog from actual device headroom and explicit model roots."""

import argparse
from copy import copy, deepcopy
from functools import cache
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "src/platform/python"), str(ROOT / "src")]
from runtime.extension import load_module
from runtime.device_plugins import discover, host_hooks, host_inventory, pool_domain
from runtime import model_package
from composition import device_plugins as builtin_device_plugins
from deployment import accelerator_class, read_deployment, placement_ids, select, fix_capacity, python_plugin_name


def devices():
    """Physical memory capacities for callers using the original catalog helper."""
    return discover(builtin_device_plugins())[0]


def local_candidates(folder, args, capacity, features, queues, backends, errors, binders, overrides, default_adapters, selected_profile=None, fixed_queues=(), *, read_package=model_package.read_package):
    choices = []
    backend_errors = []
    package_targets = ()
    packaged = model_package.package_file(folder) is not None
    # Explicit adapters can override a package. Host defaults only describe raw weights.
    defaults = () if packaged else default_adapters
    for path in (*overrides, *defaults):
        matched = load_module(path).describe(folder.resolve(), args, capacity, features, ROOT)
        if matched is not None:
            workers, candidates, *diagnostics = matched
            choices.append((workers, candidates))
            if diagnostics:
                (rejected,) = diagnostics
                for target, reason in rejected.items():
                    errors[f"{target}/{folder.name}"] = reason
                    backend_errors.append(f"{target}: {reason}")
            break
    if packaged and not choices:
        # Site profilers can mutate plan options. Each placement gets private metadata.
        release = deepcopy(read_package(folder.resolve()))
        workers, candidates, rejected, package_targets = model_package.describe_release(
            args, queues, ROOT, binders, *release, selected_profile=selected_profile, fixed_queues=fixed_queues
        )
        choices.append((workers, candidates))
        for device, reason in rejected.items():
            errors[f"{device}/{folder.name}"] = reason
            backend_errors.append(f"{device}: {reason}")
    for provider, resolve in backends:
        if provider in package_targets:
            continue
        owned = {device:q for device,q in queues.items() if q["ready"] and q["provider"] == provider}
        if owned:
            try:
                match = resolve(folder.resolve(), args, owned, ROOT)
            except Exception as error:
                errors[f"{provider}/{folder.name}"] = str(error)
                backend_errors.append(f"{provider}: {error}")
                continue
            if match is not None:
                workers, candidates = match
                if any(not p["compute"] or not set(p["compute"]) <= owned.keys() for p in candidates):
                    raise ValueError(f"backend {provider} emitted a plan outside its queues")
                choices.append((workers,candidates))
    return choices, backend_errors


def build(args):
    if getattr(args, "gpu_reserve_mib", 128) < 0:
        raise ValueError("gpu-reserve-mib must be nonnegative")
    deployment = getattr(args, "deployment", None)
    models, configured_offline, step_slice_ms, scheduler, stream = read_deployment(deployment, args.models)
    if getattr(args, "step_slice_ms", None) is not None:
        step_slice_ms = args.step_slice_ms
    device_entries = getattr(args, "device_plugin", [])
    disabled = getattr(args, "disable_device_plugin", [])
    inventory_program = os.environ.get("MUXRT_DEVICE_INVENTORY", os.environ.get("EDGE_DEVICE_INVENTORY"))
    if inventory_program is not None and deployment and not (device_entries or disabled):
        inventory = host_inventory(inventory_program)
        capacity, queues = inventory["devices"], inventory["compute_devices"]
        placements = {row.get("device", "gpu") for folder, row in models if folder is not None}
        local_providers = {queues[name]["provider"] for target in placements
                           for name in placement_ids(target, queues, queues) if queues[name]["ready"]}
        backends, package_binders, plan_profilers = host_hooks(builtin_device_plugins(), inventory, local_providers)
        errors = inventory.get("device_probe_errors", {})
        features = inventory.get("features", {})
        compute_probes = inventory.get("compute_probes", {})
        memory_probes = inventory.get("memory_probes")
        provider_overrides = inventory.get("provider_overrides", {})
    else:
        package_binders, memory_probes, compute_probes, plan_profilers = {}, {}, {}, {}
        provider_overrides = {}
        capacity, queues, backends, errors = discover(
            builtin_device_plugins(), device_entries, disabled, package_binders=package_binders, memory_probes=memory_probes,
            compute_probes=compute_probes, plan_profilers=plan_profilers, provider_overrides=provider_overrides)
        features = {device: q.get("features", []) for device, q in queues.items() if q["ready"]}
    allowed = set(getattr(args, "device", []))
    for device in allowed:
        if device not in queues:
            raise ValueError(f"unknown compute device {device}")
        if not queues[device]["ready"]:
            raise ValueError(f"{device} unavailable: {queues[device].get('reason','provider not ready')}")
    gpu_only = getattr(args, "gpu_only", False)
    gpu_queues = {name for name, queue in queues.items()
                  if queue["ready"] and accelerator_class(name, queues) == "gpu"}
    if gpu_only and not gpu_queues:
        raise ValueError("--gpu-only requires a ready GPU compute queue")
    local_queues = {name: queue for name, queue in queues.items()
                    if (not allowed or name in allowed) and (not gpu_only or name in gpu_queues)}
    overrides = getattr(args, "catalog_adapter", [])
    default_adapters = [Path(p) for p in os.environ.get("MUXRT_CATALOG_ADAPTERS", "").split(os.pathsep) if p]
    plans, plugins, prewarm = [], {}, []
    resolutions = {}
    offline = configured_offline or getattr(args, "offline", False)
    if getattr(args, "variant", None) and len(models) != 1:
        raise ValueError("--variant selects one model root")
    if not models:
        raise ValueError("provide at least one model")
    legacy = getattr(args, "legacy_elastic", False)
    if deployment and (legacy or allowed or gpu_only or getattr(args, "gpu_layers", None) is not None):
        raise ValueError("per-model deployment cannot be combined with global placement flags")
    fixed_queues = {name for name in queues if not legacy and accelerator_class(name, queues) in ("gpu", "npu")}
    cloud_rows = [row for folder, row in models if folder is None]
    if cloud_rows:
        from release_index import resolve_cloud

        cloud = resolve_cloud(cloud_rows, queues, args, ROOT, offline, provider_overrides, capacity)
        resolutions = cloud["release_resolution"]
        selected_cloud = iter(cloud["plans"])
    read_package = cache(model_package.read_package)
    for folder, row in models:
        if folder is None:
            plan = next(selected_cloud)
            plugin = plan["plugin"]
            choices, backend_errors = [({plugin: cloud["plugins"][plugin]}, [plan])], []
        else:
            model_args = args
            if "worker_python" in row:
                model_args = copy(args)
                model_args.python = row["worker_python"]
            model_queues = local_queues
            if deployment:
                eligible = placement_ids(row.get("device", "gpu"), queues, queues)
                model_queues = {k: v for k, v in queues.items() if k in eligible}
            choices, backend_errors = local_candidates(folder, model_args, capacity, features, model_queues,
                backends, errors, package_binders, overrides, default_adapters, row.get("profile"), fixed_queues,
                read_package=read_package)
        if not choices:
            if backend_errors:
                raise ValueError(f"no eligible deployment for {folder}: " + ", ".join(backend_errors))
            raise ValueError(f"no catalog adapter recognized {folder}")
        if not legacy and not allowed and getattr(args, "gpu_layers", None) is None:
            # A model assigned to a device class starts on one physical queue.
            selected = sorted({p["compute"][0] for _, candidates in choices for p in select(candidates, row, queues)})
            if selected:
                row = {**row, "device": selected[0]}
        start = len(plans)
        for workers, candidates in choices:
            if gpu_only:
                candidates = [p for p in candidates if p["compute"] and set(p["compute"]) <= gpu_queues]
            if allowed:
                candidates = [p for p in candidates if set(p["compute"]) <= allowed]
            if not legacy and not allowed and getattr(args, "gpu_layers", None) is None:
                candidates = select(candidates, row, queues)
            for candidate in candidates:
                if "worker_cpus" in row:
                    candidate["worker_cpus"] = row["worker_cpus"]
                if len(candidate["compute"]) == 1 and candidate["compute"][0] in fixed_queues:
                    fix_capacity(candidate, row)
            if getattr(args,"variant",None) and not all(p["options"].get("variant") for p in candidates):
                raise ValueError(f"adapter did not resolve the selected variant for {folder}")
            if folder is not None and (interpreter := row.get("worker_python")):
                # Catalog adapters may share a worker name across packages. Qualify
                # its launch command so two environments can coexist on one queue.
                names = {name: python_plugin_name(name, interpreter)
                         for name, command in workers.items() if command["program"] == interpreter}
                workers = {names.get(name, name): command for name, command in workers.items()}
                for plan in candidates:
                    plan["plugin"] = names.get(plan["plugin"], plan["plugin"])
            selected_workers = {plan["plugin"] for plan in candidates}
            for name, worker in workers.items():
                if deployment and name not in selected_workers:
                    continue
                if name in plugins and plugins[name] != worker:
                    raise ValueError(f"conflicting worker definition {name}")
                plugins[name] = worker
            if deployment and row.get("prewarm", True):
                prewarm.extend(p["id"] for p in candidates)
            plans.extend(candidates)
        if len(plans)==start:
            detail = "; " + ", ".join(backend_errors) if backend_errors else ""
            raise ValueError(f"no eligible deployment for {folder} on selected ready devices{detail}")
    if len({p["id"] for p in plans}) != len(plans):
        raise ValueError("duplicate plan ID")
    plans.sort(key=lambda p: p["compute"][0].startswith("cpu"))
    for flag, field in (("memory_profiles", "memory_profile"), ("execution_tiers", "execution_tiers")):
        profile_path = getattr(args, flag, None)
        if not profile_path:
            continue
        profiles = json.loads(Path(profile_path).read_text())
        matched = set()
        for plan in plans:
            key = plan["id"] if plan["id"] in profiles else plan["model"]
            if key not in profiles or len(plan["compute"]) != 1:
                continue
            device = plan["compute"][0]
            # Legacy adapters may use a physical device directly as the compute queue.
            queue = queues.get(device, {"provider": "", "memory_domains": capacity})
            if pool_domain(device, queue) is not None:
                plan[field] = profiles[key]
                matched.add(key)
        if matched != set(profiles):
            raise ValueError(f"unmatched {flag}: {sorted(set(profiles) - matched)}")
    requested = set(getattr(args, "profile_device", ()))
    if requested:
        margin = getattr(args, "device_profile_margin_percent", 15)
        if not 0 <= margin <= 100:
            raise ValueError("device profiling margin must be between 0 and 100 percent")
        matched = set()
        for plan in plans:
            if len(plan["compute"]) != 1:
                continue
            provider = queues[plan["compute"][0]]["provider"]
            if provider in requested:
                if provider not in plan_profilers:
                    raise ValueError(f"{provider} does not provide deployment profiling")
                plan_profilers[provider](plan, plugins[plan["plugin"]], margin)
                matched.add(provider)
        if requested != matched:
            raise ValueError(f"no eligible profile plan for {sorted(requested - matched)}")
    return dict(
        gpu_reserve_mib=getattr(args, "gpu_reserve_mib", 128),
        version=1,
        **({"release_resolution": resolutions} if resolutions else {}),
        **({"prewarm": prewarm} if prewarm else {}),
        **({"scheduler": scheduler} if scheduler else {}),
        **({"direct_stream": stream} if stream is not None else {}),
        **({"step_slice_ms": step_slice_ms} if step_slice_ms is not None else {}),
        live_probe=True,
        **({"memory_probes": memory_probes} if memory_probes is not None else {}),
        compute_probes=compute_probes,
        devices=capacity,
        compute_devices=queues,
        device_probe_errors=errors,
        features=features,
        plugins=plugins,
        plans=plans,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path, nargs="*")
    p.add_argument("--deployment", type=Path, help="JSON model paths and per-model device selection; omitted device selects GPU")
    p.add_argument("--legacy-elastic", action="store_true", help="replay legacy multi-device elastic catalogs")
    p.add_argument("--offline", action="store_true", help="resolve cloud releases only from cached metadata and objects")
    p.add_argument("--python", default=os.environ.get("MUXRT_MODEL_PYTHON", sys.executable))
    p.add_argument("--device", action="append", default=[], metavar="QUEUE", help="eligible compute ID; repeat to allow multiple devices")
    p.add_argument("--device-plugin", action="append", type=Path, default=[], help="trusted device provider entry; matching ID replaces built-in")
    p.add_argument("--disable-device-plugin", action="append", default=[], metavar="ID")
    p.add_argument("--catalog-adapter", action="append", type=Path, default=[], help="trusted external architecture descriptor")
    p.add_argument("--bases", type=Path)
    p.add_argument("--variant",type=Path,help="apply a local weight variant to the selected model")
    p.add_argument(
        "--chat-template",
        type=Path,
        help="optional deployment template, applied to messages and tools by the model tokenizer",
    )
    p.add_argument("--execution-tiers", type=Path, help="terminal CUDA shape tiers keyed by plan ID or model name")
    p.add_argument("--profile-device", action="append", default=[], metavar="PROVIDER", help="measure eligible plans with the named device plugin while building the catalog")
    p.add_argument("--device-profile-margin-percent", type=int, default=15, help="margin on measured graph memory")
    p.add_argument("--memory-profiles", type=Path, help="JSON profiles keyed by plan ID or model name")
    p.add_argument("--gpu-reserve-mib", type=int, default=128, help="physical GPU headroom to retain at launch")
    p.add_argument("--context", type=int, default=512)
    placement = p.add_mutually_exclusive_group()
    placement.add_argument("--gpu-only", action="store_true", help="emit plans using only ready GPU queues; retain physical memory accounting")
    placement.add_argument(
        "--gpu-layers", type=int, help="add a mixed plan with the final N layers on GPU"
    )
    p.add_argument("--kv-page-tokens", type=int, choices=(8, 16, 32, 64), help="enable paged CUDA full attention")
    p.add_argument("--kv-format", choices=["native","int8-token-head"],default="native")
    p.add_argument("--kv-pool-mib", type=int, default=32, help="per-instance physical KV page budget")
    p.add_argument("--kv-initial-mib", type=int, help="initial single-GPU KV quota; later steps request additional MiB")
    p.add_argument("--prefix-cache-mib", type=int, default=0, help="cap retained hybrid prefix snapshots")
    p.add_argument("--prefix-host-mib", type=int, default=0, help="shared host RAM reserved for evicted prefix snapshots in each pure CUDA instance")
    p.add_argument("--prefix-host-min-hits", type=int, help="minimum confirmed restores for host writeback (default 1, zero writes every eligible eviction)")
    p.add_argument("--prefix-checkpoint-tokens", type=int, default=0, help="spacing of complete hybrid prefix snapshots; zero saves each prefill step")
    p.add_argument("--prefix-share-scope", help="trusted deployment group allowed to share this instance")
    p.add_argument("--step-slice-ms", type=int, help="soft time budget per cooperative model step")
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument(
        "--decode-batch",
        type=int,
        default=1,
        help="max simultaneous greedy decode rows; reserve work memory for the batch",
    )
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    if a.step_slice_ms is not None and not 0 < a.step_slice_ms < 1 << 64:
        p.error("--step-slice-ms must be a positive uint64")
    if a.variant and not a.deployment and len(a.models) != 1:
        p.error("--variant selects one model root")
    print(json.dumps(build(a), ensure_ascii=False, indent=2))
