"""Publish ABI 1 packages as an index and acquire trusted index metadata on an edge host."""

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import urljoin, urlsplit
from urllib.request import urlopen

from runtime import model_package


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
        for role, obj in objects.items():
            obj.pop("executable")
            obj["size"] = (folder / role).stat().st_size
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


def read_index(url, cache, offline):
    if urlsplit(url).scheme not in {"http", "https"}:
        raise ValueError("release_index requires an HTTP(S) URL")
    path = cache / "indexes" / hashlib.sha256(url.encode()).hexdigest()
    if offline:
        if not path.is_file():
            return []
        raw = path.read_bytes()
    else:
        with urlopen(url, timeout=30) as response:
            raw = response.read()
    data = json.loads(raw)
    if data.get("version") != 1 or not isinstance(data.get("releases"), list):
        raise ValueError("invalid release index")
    entries = []
    for row in data["releases"]:
        spec = json.loads(row["manifest"])
        objects = {}
        roles = [model_package.MANIFEST, *spec["files"]]
        if (
            spec["abi"] != 1
            or len(roles) != len(set(roles))
            or set(roles) != row["objects"].keys()
        ):
            raise ValueError("invalid release object set")
        for role in roles:
            rel = Path(role)
            item = row["objects"][role]
            source = urljoin(url, item["source"])
            if (
                not rel.parts
                or rel.is_absolute()
                or ".." in rel.parts
                or str(rel) != role
                or urlsplit(source).scheme not in {"http", "https"}
                or not re.fullmatch("[a-f0-9]{64}", item["sha256"])
                or type(item["size"]) is not int
                or item["size"] < 0
            ):
                raise ValueError(f"invalid index object: {role}")
            objects[role] = dict(
                source=source, sha256=item["sha256"], size=item["size"]
            )
        if (
            objects[model_package.MANIFEST]["sha256"]
            != hashlib.sha256(row["manifest"].encode()).hexdigest()
            or model_package.release_revision(objects) != row["revision"]
        ):
            raise ValueError("release index digest mismatch")
        entries.append((spec, objects, row["revision"]))
    if not offline:
        atomic_write(path, raw)
    return entries


def matches_policy(plan, row):
    quality = row.get("quality")
    capacity = plan.get(
        "max_sessions",
        max(
            1,
            plan.get("decode_batch", 1),
            *plan.get("batch", {}).values(),
            *plan.get("step_batch", {}).values(),
        ),
    )
    return (
        plan["model"] == row["model"]
        and (not row.get("task") or row["task"] in plan["tasks"])
        and plan.get("context", 0) >= row.get("min_context", 0)
        and capacity >= row.get("max_sessions", 1)
        and (
            quality is None
            or (
                plan.get("quality", {}).get("suite") == quality["suite"]
                and plan["quality"]["score"] >= quality["score"]
            )
        )
    )


def resolve(entries, row, queues, args, root, binders, cache, offline):
    from deployment import select

    devices = {key: q for key, q in queues.items() if select([{"compute": [key]}], row)}
    if not any(q["ready"] for q in devices.values()):
        raise ValueError(f"requested device unavailable for {row['model']}")
    eligible = []
    rejected = []
    for order, (spec, objects, revision) in enumerate(entries):
        if spec["model"] != row["model"] or row.get("revision", revision) != revision:
            continue
        workers, plans, errors, _ = model_package.describe_release(
            args,
            devices,
            root,
            binders,
            spec,
            spec["model"],
            objects,
            revision,
            model_package.MANIFEST,
        )
        rejected.extend(errors.values())
        for plan in plans:
            if not matches_policy(plan, row):
                continue
            missing = []
            for obj in plan["release"].values():
                key = obj["sha256"] + ("-x" if obj.get("executable") else "-r")
                if not (cache / "objects" / key).is_file():
                    missing.append(obj["size"])
            if offline and missing:
                continue
            rank = (plan.get("step_ms", float("inf")), sum(missing), order, plan["id"])
            eligible.append((rank, workers[plan["plugin"]], plan))
    if not eligible:
        if rejected:
            raise ValueError("release binding failed: " + "; ".join(rejected))
        return None
    _, worker, plan = min(eligible, key=lambda item: item[0])
    if offline:
        # Keep offline execution offline even if the cache is evicted after resolution.
        for obj in plan["release"].values():
            key = obj["sha256"] + ("-x" if obj.get("executable") else "-r")
            obj["source"] = str(cache / "objects" / key)
    return {plan["plugin"]: worker}, [plan]
