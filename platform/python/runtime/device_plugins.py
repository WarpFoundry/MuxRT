"""Load trusted device providers and assemble one machine inventory."""
import json
from pathlib import Path
import subprocess

from runtime import abi1
from runtime.extension import IncompatibleTarget, load_module


def pool_domain(device, queue):
    """The allocator domain this compute queue pools memory in, or ``None``.

    A provider declares it as ``pool_domain`` on the queue; queues without the declaration
    follow the ABI 1 rule.
    """
    if "pool_domain" not in queue:
        return abi1.legacy_pool_domain(device, queue)
    domain = queue["pool_domain"]
    if domain is not None and domain not in queue["memory_domains"]:
        raise IncompatibleTarget(f"{device} declares pool domain {domain} outside its memory domains")
    return domain


def memory_backing(device, queue, fixed):
    if not fixed:
        return "unmanaged"
    return abi1.DEVICE_POOL_BACKING if pool_domain(device, queue) is not None else "worker-fixed"


def _load_provider(path, external):
    module = load_module(path, source_identity=external)
    if module.DEVICE_ABI != 1:
        raise ValueError("unsupported device plugin ABI")
    return module


def registered(builtin, extensions):
    """Load the product's built-in providers, then trusted external entries.

    The platform never searches for providers itself: the product composition names the
    built-in entry files it ships, so a provider that is not composed is never imported.
    """
    providers, errors = {}, {}
    for group, external in [(tuple(builtin), False), (extensions, True)]:
        seen = set()
        for path in group:
            try:
                module = _load_provider(path, external)
                name = module.PLUGIN_ID
            except Exception as error:
                errors[str(path)] = str(error)
                continue
            if name in seen:
                raise ValueError(f"duplicate device plugin ID {name}")
            seen.add(name)
            providers[name] = (module, external)

    return providers, errors


def _selected_modules(builtin, extension, providers):
    selected = {}
    overrides = extension.get("provider_overrides")
    if overrides is not None:
        for name in sorted(providers.intersection(overrides)):
            path = Path(overrides[name])
            try:
                module = _load_provider(path, external=True)
                if module.PLUGIN_ID != name:
                    raise ValueError(f"entry declares {module.PLUGIN_ID}")
            except Exception as error:
                raise ValueError(f"selected device provider {name} unavailable: {path}: {error}") from error
            selected[name] = module
    unresolved = providers.difference(selected)
    if unresolved:
        legacy = extension.get("device_plugins", []) if overrides is None else []
        modules, _ = registered(builtin, map(Path, legacy))
        selected.update({name: module
                         for name, (module, _) in modules.items() if name in unresolved})
    return selected


def package_binders(builtin, extension, providers):
    """Bind known site providers by their selected entry; retain legacy inventory discovery."""
    return {name: getattr(module, "bind_package", None)
            for name, module in _selected_modules(builtin, extension, providers).items()}


class PackageBinderLookup:
    """Resolve a device binding hook on its first use during one package resolution."""

    def __init__(self, builtin, extension):
        self.builtin = tuple(builtin)
        self.extension = extension
        self.binders = {}

    def get(self, provider):
        if provider not in self.binders:
            selected = package_binders(self.builtin, self.extension, {provider})
            self.binders[provider] = selected.get(provider)
        return self.binders[provider]


def host_inventory(program):
    """Read the same trusted executable inventory used by the native deployment loader."""
    report = json.loads(subprocess.check_output([program], timeout=10))
    for key in ("devices", "compute_devices"):
        if not isinstance(report.get(key), dict):
            raise ValueError(f"inventory requires {key}")
    overrides = report.get("provider_overrides", {})
    if not isinstance(overrides, dict) or any(
        not name or not isinstance(path, str) or not Path(path).is_absolute()
        for name, path in overrides.items()
    ):
        raise ValueError("provider_overrides must map provider IDs to absolute entry files")
    return report


def host_hooks(builtin, report, providers):
    """Attach implementations to reported queues without probing the devices a second time."""
    modules = _selected_modules(builtin, {"provider_overrides": report.get("provider_overrides", {})}, providers)
    plans = [(name, module.plans) for name, module in modules.items() if hasattr(module, "plans")]
    binders = {name: module.bind_package for name, module in modules.items() if hasattr(module, "bind_package")}
    profilers = {name: module.profile_plan for name, module in modules.items() if hasattr(module, "profile_plan")}
    return plans, binders, profilers


def discover(builtin, extensions=(), disabled=(), *, package_binders=None, memory_probes=None,
             compute_probes=None, plan_profilers=None, provider_overrides=None):
    providers, errors = registered(builtin, extensions)
    domains, compute, resolvers = {}, {}, []
    queue_monitors = {}
    for name, (module, external) in providers.items():
        if name in disabled:
            continue
        try:
            report = module.probe()
            memory = report["domains"]
            queues = {key: dict(row, provider=name) for key,row in report["compute"].items()}
            if any(not isinstance(n,int) or n<0 for n in memory.values()):
                raise ValueError("invalid physical memory capacity")
            if any(not isinstance(r["ready"],bool) or not r["memory_domains"] for r in queues.values()):
                raise ValueError("missing queue readiness or physical memory domains")
        except Exception as error:
            errors[name] = str(error)
            continue
        if domains.keys() & memory.keys() or compute.keys() & queues.keys():
            raise ValueError(f"device or physical domain registered twice by {name}")
        if memory_probes is not None and memory and report.get("memory_probe"):
            memory_probes[name] = {"domains": sorted(memory), "command": report["memory_probe"]}
        if report.get("compute_probe"):
            queue_monitors[name] = report["compute_probe"]
        if external and provider_overrides is not None:
            provider_overrides[name] = module.__file__
        domains.update(memory)
        compute.update(queues)
        if package_binders is not None and hasattr(module, "bind_package"):
            package_binders[name] = module.bind_package
        if plan_profilers is not None and hasattr(module, "profile_plan"):
            plan_profilers[name] = module.profile_plan
        if hasattr(module,"plans"):
            resolvers.append((name,module.plans))
    for queue in compute.values():
        if not set(queue["memory_domains"]) <= domains.keys():
            queue.update(ready=False,reason="missing physical memory domain provider")
    if compute_probes is not None:
        for name, command in queue_monitors.items():
            ready = sorted(key for key, row in compute.items() if row["provider"] == name and row["ready"])
            if ready:
                compute_probes[name] = {"queues": ready, "command": command}
    return domains, compute, resolvers, errors
