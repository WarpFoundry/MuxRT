"""Compile package plugin declarations into plan data before any model code is imported."""

import json

from runtime.plugin_contract import (
    RUNNER_ADAPTER_ROLES, IncompatibleTarget, parse_entrypoint, runner_adapter, stage_export,
)


def release_entrypoint(value, release, role):
    module, symbol = parse_entrypoint(value)
    path = module.replace(".", "/")
    if not any(name in release for name in (path + ".py", path + "/__init__.py")):
        raise ValueError(f"{role} module {module} is missing from target files")
    return module, symbol


def check_contract(contract, location):
    """Keep an ill-typed stage declaration out of a catalog shared by sibling plans."""
    if isinstance(contract, dict) and contract.keys() <= {"name", "version", "attributes"}:
        version = contract.get("version")
        attributes = contract.get("attributes", {})
        if (isinstance(contract.get("name"), str) and type(version) is int and 0 < version < 2**32
                and isinstance(attributes, dict) and all(isinstance(v, str) for v in attributes.values())):
            return
    raise ValueError(f"{location}: expected a stage contract with a string name, "
                     "a positive uint32 version and string attributes")


def same_stage_contract(required, offered):
    return (required["name"] == offered["name"] and required["version"] == offered["version"]
            and required.get("attributes", {}) == offered.get("attributes", {}))


def check_stage_placement(composition, device, warmups, *, backing=None):
    # An unselected provider does not constrain placement. Native validation
    # still checks the complete ABI declaration before any worker starts.
    if not isinstance(warmups, dict):
        raise ValueError("plugin_warmups requires an object keyed by plugin ID")
    for name, declaration in composition["providers"].items():
        check_contract(declaration["offers"], f"provider {name}")
        for stage, slots in declaration.get("requires_slots", {}).items():
            for slot, contract in slots.items():
                check_contract(contract, f"provider {name} requires {stage}.{slot}")
        modes = declaration.get("memory_backings")
        if modes is not None and (not isinstance(modes, list) or any(
            mode not in ("unmanaged", "cuda-async-pool", "worker-fixed") for mode in modes
        )):
            raise IncompatibleTarget(f"invalid memory_backings for provider {name}")
    for stage, slots in composition["stages"].items():
        for slot, requirement in slots.items():
            location = f"{stage}.{slot}"
            check_contract(requirement["requires"], location)
            provider = requirement.get("provider")
            if provider is None:
                if requirement.get("optional", False):
                    continue
                raise IncompatibleTarget(f"{location}: missing required provider")
            selected = composition["providers"].get(provider)
            if selected is None:
                raise IncompatibleTarget(f"{location}: unknown provider {provider}")
            allowed = selected.get("memory_backings")
            if backing is not None and allowed is not None and backing not in allowed:
                raise IncompatibleTarget(f"{location}: provider {provider} does not support memory backing {backing}")
            probe = selected.get("warmup")
            if (probe is not None and provider in warmups
                    and json.dumps(probe, sort_keys=True) != json.dumps(warmups[provider], sort_keys=True)):
                raise IncompatibleTarget(f"{location}: conflicting startup probe configuration for provider {provider}")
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


def configure_plugins(plan, target, release):
    if "plugin_warmups" in target:
        probes = target["plugin_warmups"]
        if not isinstance(probes, dict) or any(not name.strip() for name in probes):
            raise ValueError("plugin_warmups requires an object keyed by plugin ID")
        plan["plugin_warmups"] = probes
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
    for role in RUNNER_ADAPTER_ROLES:
        if role not in target:
            continue
        plugin = target[role]
        source, entrypoint, _ = runner_adapter(role, plugin)
        if source == "package":
            release_entrypoint(entrypoint, release, role)
        if role == "speculative_decoding" and role not in plan.get("plugin_warmups", {}):
            raise ValueError("speculative_decoding requires a registered startup probe")
        plan["options"][role] = plugin
    if "stage_entrypoints" in target:
        entries = target["stage_entrypoints"]
        composition = target.get("stage_composition", {})
        providers = composition.get("providers", {})
        if not isinstance(entries, dict) or not entries.keys() <= providers.keys():
            raise ValueError("stage_entrypoints must map declared stage provider IDs to entrypoints")
        selected = {slot["provider"] for slots in composition.get("stages", {}).values()
                    for slot in slots.values() if slot.get("provider") is not None}
        for provider, entrypoint in entries.items():
            source, entrypoint = stage_export(entrypoint)
            if source == "installed" or provider not in selected:
                parse_entrypoint(entrypoint)
            else:
                release_entrypoint(entrypoint, release, f"stage provider {provider}")
        plan["options"]["stage_entrypoints"] = entries
    if "result_encoder" in target:
        plan["result_encoder"] = target["result_encoder"]
    if "stage_composition" in target:
        plan["stage_composition"] = target["stage_composition"]
    if "memory_profile" in plan and any(key in target for key in (*RUNNER_ADAPTER_ROLES, "stage_entrypoints", "result_encoder")):
        # The worker SDK also participates in constructing the resident model. Its
        # imports are outside the hashed model release and the launcher script.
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
