"""Identify the worker environment and selected installed adapters without loading models."""

import hashlib
from functools import cache
from importlib import metadata
from importlib.machinery import PathFinder, SourceFileLoader
import json
import marshal
import os
from pathlib import Path
import sys
from zipfile import BadZipFile, ZipFile
from zipimport import zipimporter


def profile_manifest(directory, archive):
    """Read optional profiling dependencies beside the selected implementation."""
    path = directory / "muxrt-profile.json"
    if archive is None:
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return {}
    else:
        with ZipFile(archive) as bundle:
            try:
                raw = bundle.read(path.relative_to(archive).as_posix())
            except KeyError:
                return {}
    manifest = json.loads(raw)
    if not isinstance(manifest, dict):
        raise ValueError("expected a mapping of module names to profiling dependencies")
    return manifest


def source_fingerprint(spec):
    digest = hashlib.sha256()
    if isinstance(spec.loader, zipimporter):
        # The origin names a member inside the archive, not a file on disk.
        digest.update(spec.loader.get_data(spec.origin))
    else:
        with open(spec.origin, "rb") as source:
            for chunk in iter(lambda: source.read(1 << 20), b""):
                digest.update(chunk)
    entry = [spec.origin, digest.hexdigest()]
    if type(spec.loader) in (SourceFileLoader, zipimporter):
        # Python may execute timestamp-valid bytecode even after a same-size
        # source replacement. Identify the code actually selected at launch.
        code = spec.loader.get_code(spec.name)
        entry.append(hashlib.sha256(marshal.dumps(code)).hexdigest())
    return entry


def adapter_sources(module, *, helpers=None, manifest=profile_manifest, fingerprint=source_fingerprint):
    # Walk the import path without executing parent package initializers.
    search = sys.path
    parts = module.split(".")
    files = []
    for length, part in enumerate(parts, 1):
        # Search this parent's paths directly. A dotted namespace lookup asks
        # importlib for an already imported parent, which a source probe avoids.
        spec = PathFinder.find_spec(part, search)
        if spec is None:
            return None
        if spec.has_location:
            try:
                entry = fingerprint(spec)
                if helpers is not None:
                    path = Path(spec.origin)
                    archive = spec.loader.archive if isinstance(spec.loader, zipimporter) else None
                    declarations = manifest(path.parent, archive)
                    key = "__init__" if spec.submodule_search_locations is not None else part
                    names = declarations.get(key, [])
                    if not isinstance(names, list) or not all(
                        isinstance(name, str) and all(p.isidentifier() for p in name.split("."))
                        for name in names
                    ):
                        return None
                    helpers.extend(names)
                files.append(entry)
            except (OSError, ImportError, EOFError, ValueError, SyntaxError, BadZipFile):
                return None
        search = spec.submodule_search_locations
        if length < len(parts) and search is None:
            return None
    return files if spec.has_location else None


def identity():
    versions = []
    for distribution in metadata.distributions():
        info = distribution.metadata
        if name := info.get("Name"):
            versions.append((name, info.get("Version", "")))
    result = [sys.version, sorted(versions)]
    modules = json.loads(os.environ.get("MUXRT_PROFILE_ADAPTERS", "[]"))
    dependencies = json.loads(os.environ.get("MUXRT_PROFILE_MODULES", "[]"))
    # An unmarked catalog may launch the engine package worker. Its activation
    # code participates even when the release exposes no external adapter.
    if sys.argv[1:] != ["--abi-worker"]:
        # The managed worker drives calibration and reads CUDA peaks through its
        # installed sampler. A release digest covers neither implementation.
        dependencies.extend(("runtime.package_worker", "runtime.task_worker"))
        # An unmarked catalog implies the frozen ABI 1 allocator. Inline (-c) probes have no
        # file to read it from and already forfeit identity because dependencies are set.
        if "__file__" in globals():
            selected = os.environ.get("MUXRT_WORKER_MEMORY_PROVIDER")
            legacy = json.loads(Path(__file__).with_name("abi1_legacy.json").read_text())
            for provider in legacy["unmarked_catalog_worker_memory"].values():
                if selected in (None, provider):
                    dependencies.append(provider)
    if modules or dependencies:
        if "__file__" not in globals():
            return None
        # The platform's Python root, then the distribution root that holds composed plugins.
        python = Path(__file__).resolve().parents[1]
        sys.path[:0] = [str(python), str(python.parents[1])]
        sources = {}
        pending = [*modules, *dependencies]
        manifest = cache(profile_manifest)
        # A probe can reach the same parent through many selected providers.
        # The next launch starts a fresh probe and observes changed files.
        fingerprints = {}

        def fingerprint(spec):
            if spec.origin not in fingerprints:
                fingerprints[spec.origin] = source_fingerprint(spec)
            return fingerprints[spec.origin]

        while pending:
            module = pending.pop()
            if module in sources:
                continue
            helpers = []
            files = adapter_sources(module, helpers=helpers, manifest=manifest, fingerprint=fingerprint)
            if files is None:
                return None
            sources[module] = files
            pending.extend(helpers)
        if dependencies or sources.keys() - set(modules):
            return {"runtime": result, "python_modules": sources}
        result.append(sources)
    return result


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    print(json.dumps(identity()))
