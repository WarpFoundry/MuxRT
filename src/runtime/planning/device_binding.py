"""Translate a device provider's package binding into host-side target constraints."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json


@dataclass
class DeviceBinding:
    worker: str | None
    command: dict | None
    options: dict
    input_equals: dict
    input_optional: set[str]
    batch_resident_mib: dict | None


def bind_device(binders, device, queue, target, release):
    required = dict(target.get("input_equals", {}))
    optional = target.get("input_optional", [])
    if not isinstance(optional, list) or not set(optional) <= required.keys():
        raise ValueError("input_optional must list paths declared in input_equals")
    result = DeviceBinding(None, None, {}, required, set(optional), target.get("batch_resident_mib"))
    if "provider_options" not in target:
        return result

    bind = binders.get(queue["provider"])
    if bind is None:
        raise ValueError("device provider does not implement bind_package")
    # The provider owns its arguments. Other candidates still use the original inventory and release.
    reply = bind(deepcopy(dict(queue, id=device)), deepcopy(target), deepcopy(release))
    result.worker, result.command, result.options, *constraints = reply
    if not constraints:
        return result
    required_inputs, *extra = constraints
    device_optional = set(extra[0]) if extra else set()
    if len(extra) > 2 or not device_optional <= required_inputs.keys():
        raise ValueError("invalid optional device input constraints")
    if len(extra) == 2:
        result.batch_resident_mib = extra[1]
    for path, expected in required_inputs.items():
        if path in required and json.dumps(required[path], sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError(f"target input constraint conflicts with device at {path}")
        if path not in device_optional:
            result.input_optional.discard(path)
        elif path not in required:
            result.input_optional.add(path)
        required[path] = expected
    return result
