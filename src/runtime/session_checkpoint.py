"""Bounded directory-v1 checkpoints for cooperative model packages."""

import json
from pathlib import Path


def check_size(size, allowance):
    if allowance is not None and size > allowance:
        raise ValueError(f"checkpoint needs {size} bytes in cpu, allowance {allowance}")


class PayloadWriter:
    def __init__(self, stream, size):
        self.stream = stream
        self.remaining = size

    def write(self, data):
        size = memoryview(data).nbytes
        if size > self.remaining:
            raise ValueError("checkpoint writer exceeded its declared payload size")
        count = self.stream.write(data)
        self.remaining -= count
        return count


class PackageCheckpoint:
    # Persisted ABI identifier also participates in the snapshot compatibility digest.
    protocol = "edge-model-checkpoint-v1"
    verified_input_snapshot = True

    @staticmethod
    def verify_boundary(sequence, boundary, expected):
        if expected is None:
            return
        # Compare JSON types as well as values (Python equates True and 1).
        cursor = (
            {"next_sequence": sequence, "partial": boundary.get("update")}
            if boundary is not None else None
        )
        if json.dumps(cursor, sort_keys=True, allow_nan=False) != json.dumps(
            expected, sort_keys=True, allow_nan=False
        ):
            raise ValueError("checkpoint does not match committed input sequence and partial output")

    def __init__(self, plan, model, schema):
        self.model = model
        self.tasks = plan["tasks"]
        codec = self.codec(plan, schema, getattr(model, "checkpoint_compatibility", None))
        self.group = codec["snapshot_group"]

    @classmethod
    def codec(cls, plan, schema, compatibility=None):
        if not isinstance(schema, str) or not schema:
            raise ValueError("checkpoint_format must be a nonempty format identifier")
        identity = [cls.protocol, plan["model"], plan["options"]["revision"], schema]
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
        return {
            "snapshot_protocol": cls.protocol,
            "snapshot_group": json.dumps(identity, sort_keys=True, separators=(",", ":")),
        }

    @classmethod
    def for_model(cls, plan, model):
        schema = getattr(model, "checkpoint_format", None)
        if schema is None:
            return None
        for method in ("checkpoint_size", "write_checkpoint", "read_checkpoint"):
            if not callable(getattr(model, method, None)):
                raise TypeError(f"checkpoint_format requires {method}")
        return cls(plan, model, schema)

    def _header(self, ident, session, size):
        meta = {
            "group": self.group,
            "id": ident,
            "task": session.task,
            "sequence": session.sequence,
            "boundary": session.boundary,
            "payload_bytes": size,
        }
        return json.dumps(meta, separators=(",", ":"), allow_nan=False).encode()

    def staging_bound(self, ident, session):
        bound = getattr(self.model, "checkpoint_payload_bound", None)
        if bound is None:
            return None
        size = bound(session.state)
        if type(size) is int and 0 <= size < 1 << 64:
            return size + len(self._header(ident, session, size))
        return None

    def export(self, ident, session, directory, allowance, *, expected_boundary=None):
        self.verify_boundary(session.sequence, session.boundary, expected_boundary)
        size = self.model.checkpoint_size(session.state)
        if type(size) is not int or size < 0:
            raise ValueError("invalid declared checkpoint size")
        check_size(size, allowance)
        header = self._header(ident, session, size)
        total = size + len(header)
        check_size(total, allowance)
        directory = Path(directory)
        with (directory / "state.bin").open("wb") as stream:
            writer = PayloadWriter(stream, size)
            self.model.write_checkpoint(session.state, writer)
            if writer.remaining:
                raise ValueError(
                    "checkpoint writer did not complete its declared payload"
                )
        (directory / "session.json").write_bytes(header)
        return {"bytes": total, "payload_bytes": size}

    def restore(self, ident, directory, allowance, *, expected_boundary=None):
        folder = Path(directory)
        header, payload = folder / "session.json", folder / "state.bin"
        size = payload.stat().st_size
        total = size + header.stat().st_size
        check_size(total, allowance)
        meta = json.loads(header.read_bytes())
        if (
            meta["group"] != self.group
            or meta["id"] != ident
            or meta["task"] not in self.tasks
            or meta["payload_bytes"] != size
        ):
            raise ValueError("incompatible model package checkpoint")
        task, sequence, boundary = meta["task"], meta["sequence"], meta["boundary"]
        self.verify_boundary(sequence, boundary, expected_boundary)
        with payload.open("rb") as stream:
            state = self.model.read_checkpoint(task, stream)
        return task, state, sequence, boundary, {"bytes": total, "payload_bytes": size}
