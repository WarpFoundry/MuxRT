"""Identify the worker environment and selected installed adapters without loading models."""

import hashlib
from importlib import metadata
from importlib.machinery import PathFinder, SourceFileLoader
import json
import marshal
import os
from pathlib import Path
import sys
from zipimport import zipimporter


def adapter_sources(module):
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
                files.append(entry)
            except (OSError, ImportError, EOFError, ValueError, SyntaxError):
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
        dependencies.extend(("runtime.activation", "runtime.release_modules", "runtime.extension",
                             "runtime.task_worker", "runtime.worker_frames", "runtime.worker_memory"))
        if os.environ.get("MUXRT_WORKER_MEMORY_PROVIDER", "plugins.devices.cuda.device_plugin") == "plugins.devices.cuda.device_plugin":
            dependencies.extend(("plugins.devices.cuda.device_plugin", "plugins.devices.cuda.profile_memory",
                                 "plugins.devices.cuda.fixed_pool"))
    # Older ABI-worker catalogs list the binding SDK from before its declaration
    # parser became a separate module. Identify the code they execute today.
    if "runtime.extension" in dependencies or "runtime.release_modules" in dependencies:
        dependencies.append("runtime.plugin_contract")
    # Session ownership and the callable adapter participate in measured worker turns.
    # Static catalogs from before the split may identify only the session driver.
    if "runtime.task_worker" in dependencies or "runtime.task_worker" in modules:
        dependencies.extend(("runtime.worker_sessions", "runtime.forward"))
    if modules or dependencies:
        if "__file__" not in globals():
            return None
        src = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(src))
        sys.path.append(str(src / "compat/plugin-paths"))
        sources = {module: adapter_sources(module) for module in dict.fromkeys([*modules, *dependencies])}
        if any(files is None for files in sources.values()):
            return None
        if dependencies:
            return {"runtime": result, "python_modules": sources}
        result.append(sources)
    return result


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    print(json.dumps(identity()))
