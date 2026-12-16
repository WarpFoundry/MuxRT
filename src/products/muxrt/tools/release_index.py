"""Publish ABI 1 packages and pass deployment inventory to the native selector."""

import hashlib
import json
import os
from pathlib import Path
import tempfile

from runtime import model_package
from runtime.controller import native_request


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def publish_index(packages, directory):
    """Objects precede the atomic index replacement. Package order breaks performance ties."""
    from publish import publish

    entries = []
    for folder in packages:
        manifest = folder / model_package.MANIFEST
        source = manifest.read_bytes()
        spec = json.loads(source)
        if spec.get("abi") != 1 or not spec.get("model") or not spec.get("targets"):
            raise ValueError(f"{manifest} requires an ABI 1 model name and targets")
        roles = [manifest.name, *spec["files"]]
        if len(set(roles)) != len(roles):
            raise ValueError("duplicate release role")
        objects = publish(
            directory / "objects",
            [f"{role}={folder / role}" for role in roles],
            "objects",
        )
        for obj in objects.values():
            obj.pop("executable")
            obj["size"] = (directory / obj["source"]).stat().st_size
        if hashlib.sha256(source).hexdigest() != objects[manifest.name]["sha256"]:
            raise ValueError("manifest changed during publication")
        entries.append(
            dict(
                manifest=source.decode(),
                objects=objects,
                revision=model_package.release_revision(objects),
            )
        )
    atomic_write(
        directory / "index.json",
        json.dumps(dict(version=1, releases=entries), indent=2).encode(),
    )


def resolve_cloud(rows, queues, args, root, offline, provider_overrides, capacity=None):
    """Delegate ranking, offline retention and integrity checks to the SDK resolver."""
    request = dict(
        deployment=dict(models=rows, offline=offline),
        inventory=dict(devices=capacity, compute_devices=queues, plans=[], plugins={}, prewarm=[]),
        root=str(args.deployment.parent.resolve()),
        extension=dict(python=args.python, provider_overrides=provider_overrides),
    )
    return native_request("resolve-cloud", request, root=root)
