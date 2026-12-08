"""Read a package declaration and identify the code and weights in its release."""

import ast
import hashlib
import json
from pathlib import Path

ENTRY = "muxrt_model.py"
MANIFEST = "muxrt_model.json"


def package_file(folder):
    # An explicit deployment manifest takes precedence over an embedded declaration.
    for name in (MANIFEST, "edge_model.json", ENTRY, "edge_model.py"):
        if (folder / name).is_file():
            return name
    return None


def definition(source):
    for node in ast.parse(source, filename=ENTRY).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in ("MUXRT_MODEL", "EDGE_MODEL") for t in node.targets
        ):
            spec = ast.literal_eval(node.value)
            if spec["abi"] != 1:
                raise ValueError("unsupported MUXRT_MODEL ABI")
            return spec
    raise ValueError(f"{ENTRY} must declare a MUXRT_MODEL dictionary literal")


def _file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def artifacts(folder, declaration, filenames, source):
    objects = {}
    shards = []
    for name in [declaration, *filenames]:
        path = Path(name)
        if (
            not path.parts
            or path.is_absolute()
            or ".." in path.parts
            or str(path) != name
            or name in objects
        ):
            raise ValueError(f"invalid package file {name!r}")
        item = folder / path
        obj = objects[name] = {"source": str(item)}
        if name == declaration:
            obj["sha256"] = hashlib.sha256(source).hexdigest()
        elif item.stat().st_size >= 8 << 20:
            shards.append((name, item))
        else:
            obj["sha256"] = _file_sha256(item)
    if len(shards) > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(4, len(shards))) as workers:
            digests = workers.map(_file_sha256, (path for _, path in shards))
            for (name, _), digest in zip(shards, digests):
                objects[name]["sha256"] = digest
    elif shards:
        name, item = shards[0]
        objects[name]["sha256"] = _file_sha256(item)
    return objects, release_revision(objects)


def release_revision(objects):
    # Content identity survives moving an identical package to another directory.
    hashes = {name: item["sha256"] for name, item in objects.items()}
    revision = hashlib.sha256(
        json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return revision


def read_package(folder):
    """Read one local release independently of the plans that will use it."""
    declaration = package_file(folder)
    if declaration is None:
        raise ValueError(f"missing model package declaration in {folder}")
    source = (folder / declaration).read_bytes()
    if declaration.endswith(".json"):
        spec = json.loads(source)
        if spec["abi"] != 1:
            raise ValueError("unsupported model manifest ABI")
    else:
        spec = definition(source)
    if not spec["tasks"] or not spec["targets"]:
        raise ValueError("model package must declare tasks and deployment targets")
    release, revision = artifacts(folder, declaration, spec["files"], source)
    model = spec.get("model", folder.name)
    return spec, model, release, revision, declaration
