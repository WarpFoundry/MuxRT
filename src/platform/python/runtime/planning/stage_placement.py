"""Check a release's stage contracts against a proposed device before binding it."""

from copy import deepcopy
import json

from runtime import abi1
from runtime.plugin_contract import IncompatibleTarget


def check_fields(declaration, allowed, location):
    # These ABI objects also use deny_unknown_fields in the native plan reader.
    unknown = declaration.keys() - allowed
    if unknown:
        raise ValueError(f"{location}: unknown fields {sorted(unknown)}")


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


def specialize_stages(target, queue):
    """Bind per-slot feature alternatives without changing sibling queues."""
    composition = target["stage_composition"]
    resolved = target
    required = set()
    for stage, slots in composition["stages"].items():
        for name, slot in slots.items():
            if "variants" not in slot:
                continue
            if resolved is target:
                resolved = deepcopy(target)
            bound = resolved["stage_composition"]["stages"][stage][name]
            variants = bound.pop("variants")
            if not isinstance(variants, list) or not variants:
                raise ValueError(f"invalid variants at {stage}.{name}")
            selected = False
            for variant in variants:
                if not isinstance(variant, dict) or set(variant) != {"features", "provider"}:
                    raise ValueError(f"invalid variant at {stage}.{name}")
                features, provider = variant["features"], variant["provider"]
                if (not isinstance(provider, str) or not provider.strip()
                        or provider not in composition["providers"]
                        or not isinstance(features, list) or not features
                        or not all(isinstance(f, str) and f.strip() for f in features)):
                    raise ValueError(f"invalid feature condition or undeclared provider at {stage}.{name}")
                if not selected and set(features).issubset(queue.get("features", [])):
                    bound["provider"] = provider
                    required.update(features)
                    selected = True
    if required:
        tags = resolved.setdefault("requires", [])
        tags.extend(sorted(required.difference(tags)))
    return resolved


def check_stage_placement(composition, device, warmups, *, backing=None):
    # An unselected provider does not constrain placement. Native validation
    # still checks the complete ABI declaration before any worker starts.
    if not isinstance(warmups, dict):
        raise ValueError("plugin_warmups requires an object keyed by plugin ID")
    check_fields(composition, {"stages", "providers"}, "stage_composition")
    for name, declaration in composition["providers"].items():
        check_fields(declaration, {"offers", "devices", "memory_backings", "warmup", "requires_slots"},
                     f"provider {name}")
        check_contract(declaration["offers"], f"provider {name}")
        for stage, slots in declaration.get("requires_slots", {}).items():
            for slot, contract in slots.items():
                check_contract(contract, f"provider {name} requires {stage}.{slot}")
        devices = declaration.get("devices")
        if not isinstance(devices, list) or any(not isinstance(d, str) for d in devices):
            raise ValueError(f"provider {name}: devices must be a list of device IDs or families")
        modes = declaration.get("memory_backings")
        if modes is not None and (not isinstance(modes, list) or any(
            mode not in abi1.MEMORY_BACKINGS for mode in modes
        )):
            raise IncompatibleTarget(f"invalid memory_backings for provider {name}")
    for stage, slots in composition["stages"].items():
        for slot, requirement in slots.items():
            location = f"{stage}.{slot}"
            check_fields(requirement, {"requires", "provider", "optional"}, location)
            check_contract(requirement["requires"], location)
            if not stage or not slot or not requirement["requires"]["name"]:
                raise ValueError(f"{location}: empty stage, slot or contract name")
            provider = requirement.get("provider")
            optional = requirement.get("optional", False)
            if type(optional) is not bool:
                raise ValueError(f"{location}: optional must be a boolean")
            if provider is None:
                if optional:
                    continue
                raise IncompatibleTarget(f"{location}: missing required provider")
            if not isinstance(provider, str) or not provider:
                raise ValueError(f"{location}: provider must be a nonempty ID")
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
