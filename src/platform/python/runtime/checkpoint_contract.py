"""The persisted package checkpoint identity shared by the planner and the worker."""

import json

from runtime.state_spec import digest as state_spec_digest

PROTOCOL = "edge-model-checkpoint-v1"


def checkpoint_codec(plan, schema, compatibility=None, *, protocol=PROTOCOL):
    if not isinstance(schema, str) or not schema:
        raise ValueError("checkpoint_format must be a nonempty format identifier")
    identity = [protocol, plan["model"], plan["options"]["revision"], schema]
    if compatibility is not None:
        if not isinstance(compatibility, str) or not compatibility.strip():
            raise ValueError("checkpoint_compatibility must be a nonempty identifier")
        identity.extend(["compatible", compatibility])
    elif plan.get("profile"):
        identity.extend(["profile", plan["id"]])
    else:
        # Catalogs carry the declaration. Workers receive only the resolved slots.
        bindings = plan.get("stage_bindings")
        if bindings is None:
            bindings = {
                stage: {slot: spec["provider"] for slot, spec in slots.items() if spec.get("provider")}
                for stage, slots in (plan.get("stage_composition") or {}).get("stages", {}).items()
            }
            bindings = {stage: slots for stage, slots in bindings.items() if slots}
        if bindings:
            identity.extend(["stages", plan["compute"], bindings])
    # A declared state shape is part of what a snapshot means; undeclared plans keep ABI 1 groups.
    if (state := state_spec_digest(plan.get("state_spec"))) is not None:
        identity.extend(["state", state])
    return {
        "snapshot_protocol": protocol,
        "snapshot_group": json.dumps(identity, sort_keys=True, separators=(",", ":")),
    }
