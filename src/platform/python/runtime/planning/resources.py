"""Compile a target's input limits and per-domain resource envelope before admission."""

import re


def budget(declared, device, domains):
    amounts = {}
    for domain, mib in declared.items():
        domain = device if domain == "$device" else domain
        if (
            domain not in domains
            or domain in amounts
            or type(mib) is not int
            or not 0 <= mib < 1 << 64
        ):
            raise ValueError(f"invalid MiB budget for {domain} on {device}")
        amounts[domain] = mib
    return amounts


def valid_pointer(path):
    return isinstance(path, str) and re.fullmatch(r"(?:/(?:[^~/]|~[01])*)*", path) is not None


def valid_array_limit(limit):
    if type(limit) is int:
        return 0 <= limit < 2**64
    if not isinstance(limit, dict) or limit.keys() not in ({"only"}, {"except"}):
        return False
    values = next(iter(limit.values()))
    return (isinstance(values, list) and bool(values)
            and all(type(v) is int and 0 <= v < 2**64 for v in values)
            and all(a < b for a, b in zip(values, values[1:])))


def resource_envelope(target, *, model, tasks, device, memory_domains, batch_resident):
    envelope = {}
    if "outside_pool_mib" in target:
        headroom = target["outside_pool_mib"]
        if type(headroom) is not int or not 0 <= headroom < 1 << 64:
            raise ValueError("outside_pool_mib must be a nonnegative integer in MiB")
        envelope["fixed_memory"] = {"outside_pool_mib": headroom}
    for field in ("context", "chunk", "decode_batch"):
        if field in target:
            limit = target[field]
            if type(limit) is not int or limit < 1:
                raise ValueError(f"{field} must be a positive integer")
            envelope[field] = limit

    if "execution_tiers" in target:
        envelope["execution_tiers"] = target["execution_tiers"]
    if "memory_profile" in target:
        envelope["memory_profile"] = target["memory_profile"]
    if "state_spec" in target:
        envelope["state_spec"] = target["state_spec"]
    if "execution_plan" in target:
        envelope["execution_plan"] = target["execution_plan"]

    if "input_max_items" in target:
        bounds = target["input_max_items"]
        if not isinstance(bounds, dict) or not bounds.keys() <= set(tasks):
            raise ValueError("input_max_items must be keyed by supported task")
        for task, arrays in bounds.items():
            if not isinstance(arrays, dict) or any(
                not valid_pointer(path) or not valid_array_limit(limit)
                for path, limit in arrays.items()
            ):
                raise ValueError(f"invalid input_max_items bounds for {task}")
        envelope["input_max_items"] = bounds

    for field in ("resident_mib", "work_mib", "session_mib", "load_work_mib"):
        if field == "load_work_mib" and field not in target:
            continue
        envelope[field] = budget(target[field], device, memory_domains)
    if "lazy_session_domains" in target:
        domains = target["lazy_session_domains"]
        if not isinstance(domains, list):
            raise ValueError("lazy_session_domains must be a list")
        resolved = [device if d == "$device" else d for d in domains]
        if len(set(resolved)) != len(resolved) or any(
            d not in envelope["session_mib"] for d in resolved
        ):
            raise ValueError(
                "lazy_session_domains must name distinct session budget domains"
            )
        envelope["lazy_session_domains"] = resolved
    if "max_sessions" in target:
        limit = target["max_sessions"]
        if type(limit) is not int or limit < 1:
            raise ValueError("max_sessions must be a positive integer")
        envelope["max_sessions"] = limit
    if "cache_growth_mib" in target:
        envelope["cache_growth_mib"] = budget(
            target["cache_growth_mib"], device, memory_domains
        )
    if batch_resident is not None:
        if not isinstance(batch_resident, dict):
            raise ValueError("device binding must resolve batch_resident_mib by width")
        envelope["batch_resident_mib"] = {
            width: budget(row, device, memory_domains)
            for width, row in batch_resident.items()
        }
    if "batch_work_mib" in target:
        envelope["batch_work_mib"] = [
            budget(row, device, memory_domains)
            for row in target["batch_work_mib"]
        ]
    if "input_workspace" in target:
        profiles = {}
        single = (envelope.get("batch_work_mib") or [envelope["work_mib"]])[0]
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
                work = budget(tier["work_mib"], device, memory_domains)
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
        envelope["input_workspace"] = profiles
    if "phase_work_mib" in target:
        envelope["phase_work_mib"] = {
            phase: budget(row, device, memory_domains)
            for phase, row in target["phase_work_mib"].items()
        }
    for field in ("batch", "step_batch"):
        if field in target:
            limits = target[field]
            for task, width in limits.items():
                if task not in tasks or type(width) is not int or width < 1:
                    raise ValueError(f"{model}: invalid {field} width for {task}")
            envelope[field] = limits
    if "open_batch_work" in target:
        rules = target["open_batch_work"]
        if not isinstance(rules, dict):
            raise ValueError("open_batch_work must map tasks to rules")
        for task, rule in rules.items():
            if (
                envelope.get("batch", {}).get(task, 1) < 2
                or not isinstance(rule, dict)
                or set(rule) != {"pointer", "limit", "padded"}
                or not valid_pointer(rule["pointer"])
                or type(rule["limit"]) is not int
                or not 0 < rule["limit"] < 2**64
                or type(rule["padded"]) is not bool
            ):
                raise ValueError(f"invalid open_batch_work for {task}")
        envelope["open_batch_work"] = rules
    return envelope
