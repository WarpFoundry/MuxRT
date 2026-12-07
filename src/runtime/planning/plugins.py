"""Compile package plugin declarations into plan data before any model code is imported."""

from runtime.plugin_contract import (
    LEGACY_ROLES, RUNNER_ADAPTER_ROLES, keys_ok, parse_entrypoint, parse_native_entrypoint, runner_adapter, stage_export,
    stage_signature,
)

# Compatibility for earlier callers of the catalog planner.
from .stage_placement import check_stage_placement, same_stage_contract


def release_entrypoint(value, release, role):
    module, symbol = parse_entrypoint(value)
    path = module.replace(".", "/")
    if not any(name in release for name in (path + ".py", path + "/__init__.py")):
        raise ValueError(f"{role} module {module} is missing from target files")
    return module, symbol


def _plugin_warmups(plan, target, release):
    if "plugin_warmups" in target:
        probes = target["plugin_warmups"]
        if not isinstance(probes, dict) or any(not name.strip() for name in probes):
            raise ValueError("plugin_warmups requires an object keyed by plugin ID")
        plan["plugin_warmups"] = probes


def _plugin_warmup_cases(plan, target, release):
    if "plugin_warmup_cases" in target:
        cases = target["plugin_warmup_cases"]
        declared = set(plan.get("plugin_warmups", {}))
        declared.update(name for name, provider in target.get("stage_composition", {}).get("providers", {}).items()
                        if provider.get("warmup") is not None)
        if not isinstance(cases, dict) or not cases.keys() <= declared:
            raise ValueError("plugin_warmup_cases requires a declared probe for each plugin")
        if any(not isinstance(inputs, list) or not inputs for inputs in cases.values()):
            raise ValueError("plugin_warmup_cases requires nonempty lists of probe inputs")
        plan["plugin_warmup_cases"] = cases


def _runner_adapters(plan, target, release):
    for role in RUNNER_ADAPTER_ROLES:
        if role not in target:
            continue
        plugin = target[role]
        source, entrypoint, _ = runner_adapter(role, plugin)
        if source == "package":
            release_entrypoint(entrypoint, release, role)
        if LEGACY_ROLES[role]["needs_probe"] and role not in plan.get("plugin_warmups", {}):
            raise ValueError(f"{role} requires a registered startup probe")
        plan["options"][role] = plugin


def _stage_entrypoints(plan, target, release):
    if "stage_entrypoints" not in target:
        return
    entries = target["stage_entrypoints"]
    composition = target.get("stage_composition", {})
    providers = composition.get("providers", {})
    if not isinstance(entries, dict) or not entries.keys() <= providers.keys():
        raise ValueError("stage_entrypoints must map declared stage provider IDs to entrypoints")
    selected = {slot["provider"] for slots in composition.get("stages", {}).values()
                for slot in slots.values() if slot.get("provider") is not None}
    for provider, entrypoint in entries.items():
        declared = stage_signature(entrypoint)
        if declared is not None and not keys_ok(declared):
            raise ValueError(f"stage provider {provider} signature must be an object with params and returns lists of type names")
        source, entrypoint = stage_export(entrypoint)
        if source == "tvm_ffi":
            library, _ = parse_native_entrypoint(entrypoint)
            if provider in selected and library not in release:
                raise ValueError(f"stage provider {provider} library {library} is missing from target files")
        elif source == "installed" or provider not in selected:
            parse_entrypoint(entrypoint)
        else:
            release_entrypoint(entrypoint, release, f"stage provider {provider}")
    plan["options"]["stage_entrypoints"] = entries


def _result_encoder(plan, target, release):
    if "result_encoder" in target:
        plan["result_encoder"] = target["result_encoder"]


def _stage_composition(plan, target, release):
    if "stage_composition" in target:
        plan["stage_composition"] = target["stage_composition"]


def _worker_sdk_modules(plan, target, release):
    """The worker SDK helps build the resident model, so its imports join the memory profile."""
    if "memory_profile" in plan and any(key in target for key in (*RUNNER_ADAPTER_ROLES, "stage_entrypoints", "result_encoder")):
        # Its imports are outside the hashed model release and the launcher script.
        profile = plan["memory_profile"]
        modules = profile.get("python_modules", [])
        if not isinstance(modules, list) or not all(isinstance(name, str) for name in modules):
            raise ValueError("memory_profile.python_modules must be a list of module names")
        if "result_encoder" in target:
            module, _ = parse_entrypoint(target["result_encoder"])
            modules = [*modules, module, "runtime.worker_frames", "runtime.task_worker", "runtime.worker_memory"]
        plan["memory_profile"] = dict(profile, python_modules=list(dict.fromkeys([
            *modules, "runtime.activation", "runtime.release_modules", "runtime.extension", "runtime.plugin_contract",
        ])))


# Each plugin mechanism compiles its own declaration. Order matters where one reads another's
# output: cases read warmups, the speculative runner needs its probe, and the profile sees them all.
MECHANISMS = (
    _plugin_warmups,
    _plugin_warmup_cases,
    _runner_adapters,
    _stage_entrypoints,
    _result_encoder,
    _stage_composition,
    _worker_sdk_modules,
)


def configure_plugins(plan, target, release):
    for mechanism in MECHANISMS:
        mechanism(plan, target, release)
