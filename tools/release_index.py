"""Publish ABI 1 packages as an index and acquire trusted index metadata on an edge host."""

from copy import copy
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit
from urllib.request import urlopen

from deployment import select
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


def read_index(url, cache, offline):
    if urlsplit(url).scheme not in {"http", "https"}:
        raise ValueError("release_index requires an HTTP(S) URL")
    path = cache / "indexes" / hashlib.sha256(url.encode()).hexdigest()
    if not offline:
        try:
            with urlopen(url, timeout=30) as response:
                raw = response.read()
        except HTTPError:
            raise
        except (URLError, TimeoutError) as error:
            cause = getattr(error, "reason", error)
            if not (
                isinstance(cause, (TimeoutError, socket.gaierror, ConnectionError))
                or getattr(cause, "errno", None)
                in {errno.ENETUNREACH, errno.EHOSTUNREACH}
            ):
                raise
            offline = True
    if offline:
        entries = (
            decode_index(url, json.loads(path.read_bytes())) if path.is_file() else []
        )
        return entries, {revision for _, _, revision in entries}
    data = json.loads(raw)
    entries = decode_index(url, data)
    current = {revision for _, _, revision in entries}
    retained = set()
    if path.is_file():
        previous = json.loads(path.read_bytes())
        for record, entry in zip(
            previous["releases"], decode_index(url, previous), strict=True
        ):
            _, objects, revision = entry
            manifest = objects[model_package.MANIFEST]
            if (
                revision not in current
                and revision not in retained
                and object_path(cache, manifest).is_file()
            ):
                entries.append(entry)
                retained.add(revision)
                data["releases"].append(record)
    atomic_write(path, json.dumps(data).encode())
    return entries, retained


def decode_index(url, data):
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


def object_path(cache, item):
    mode = "x" if item.get("executable") else "r"
    return cache / "objects" / f"{item['sha256']}-{mode}"


def resolve(entries, row, queues, args, root, binders, cache, cached_only):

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
            skip_mismatches=True,
        )
        rejected.extend(errors.values())
        for plan in plans:
            if not matches_policy(plan, row):
                continue
            missing = [
                obj["size"]
                for obj in plan["release"].values()
                if not object_path(cache, obj).is_file()
            ]
            if revision in cached_only and missing:
                continue
            rank = (plan.get("step_ms", float("inf")), sum(missing), order, plan["id"])
            eligible.append((rank, workers[plan["plugin"]], plan))
    if not eligible:
        if rejected:
            raise ValueError("release binding failed: " + "; ".join(rejected))
        return None
    _, worker, plan = min(eligible, key=lambda item: item[0])
    if plan["options"]["revision"] in cached_only:
        # Keep offline execution offline even if the cache is evicted after resolution.
        plan["release"] = {
            name: dict(obj, source=str(object_path(cache, obj)))
            for name, obj in plan["release"].items()
        }
    return {plan["plugin"]: worker}, [plan]


def deployment_candidate(indexes, row, queues, args, root, binders, cache, offline):
    url = row["release_index"]
    if url not in indexes:
        indexes[url] = read_index(url, cache, offline)
    entries, cached_only = indexes[url]
    chosen = resolve(entries, row, queues, args, root, binders, cache, cached_only)
    if chosen is not None:
        route = "optimized"
        reason = (
            "cached_compatible_release"
            if chosen[1][0]["options"]["revision"] in cached_only
            else "compatible_release"
        )
    else:
        folder = row.get("fallback_package")
        if folder is None or "revision" in row:
            raise ValueError(f"no compatible optimized release for {row['model']}")
        fallback_args = copy(args)
        fallback_args.python = row.get("fallback_python", args.python)
        workers, plans, errors, _ = model_package.describe_targets(
            folder, fallback_args, queues, root, binders
        )
        candidates = [p for p in select(plans, row) if matches_policy(p, row)]
        if not candidates:
            raise ValueError(
                f"incompatible fallback package for {row['model']}: {errors}"
            )
        plan = min(candidates, key=lambda p: (p.get("step_ms", float("inf")), p["id"]))
        worker = workers[plan["plugin"]]
        plan["plugin"] += "@fallback@" + plan["id"]
        chosen = {plan["plugin"]: worker}, [plan]
        route, reason = "fallback", "no_eligible_optimized_release"
    for plan in chosen[1]:
        plan["options"]["muxrt_resolution"] = {"route": route, "reason": reason}
    return chosen, route
