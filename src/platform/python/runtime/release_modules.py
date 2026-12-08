"""Resolve the package factory, runner adapters and selected stage handles at load time."""

from functools import cached_property
from hashlib import sha256
import importlib
import os
from pathlib import Path
import sys
from types import ModuleType

from runtime.extension import load_module
from runtime.plugin_contract import (
    RUNNER_ADAPTER_ROLES, check_native_signature, native_signature, parse_entrypoint, parse_native_entrypoint,
    runner_adapter, stage_export, stage_signature,
)


def exported_callable(module, symbol, entrypoint, role):
    implementation = getattr(module, symbol, None)
    if not callable(implementation):
        raise TypeError(f"{role} requires callable {entrypoint}")
    return implementation


def installed_callable(entrypoint, role, release_root=None):
    name, symbol = parse_entrypoint(entrypoint)
    if release_root is not None:
        directory = Path(release_root).resolve()
        # Check each parent before resolving a child can execute its initializer.
        parts = name.split(".")
        for length in range(1, len(parts) + 1):
            parent = ".".join(parts[:length])
            spec = importlib.util.find_spec(parent)
            if spec is None:
                raise ModuleNotFoundError(f"installed {role} requires module {parent}")
            if spec.has_location and Path(spec.origin).resolve().is_relative_to(directory):
                raise ValueError(f"installed {role} is shadowed by release module {parent}")
    return exported_callable(importlib.import_module(name), symbol, entrypoint, role)


class ReleaseModules:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()

    @cached_property
    def namespace(self):
        directory = self.directory
        initializer = directory / "__init__.py"
        if initializer.is_file():
            return load_module(initializer)
        # Python caches submodules by qualified name, including across loads.
        name = f"_muxrt_release_{sha256(os.fsencode(directory)).hexdigest()}"
        if name not in sys.modules:
            package = ModuleType(name)
            package.__path__ = [str(directory)]
            sys.modules[name] = package
        return sys.modules[name]

    def module(self, name):
        if name == "__init__":
            return self.namespace
        return importlib.import_module(f"{self.namespace.__name__}.{name}")

    def native_callable(self, entrypoint, role, signature=None):
        """Load a release library through tvm-ffi inside this worker process only.

        A declared signature is checked against the library's own metadata before the
        function is returned, so a mismatched build is rejected at load time, not at a call.
        """
        library, symbol = parse_native_entrypoint(entrypoint)
        path = (self.directory / library).resolve()
        if not path.is_relative_to(self.directory) or not path.is_file():
            raise FileNotFoundError(f"{role} library {library} is not in the release")
        try:
            import tvm_ffi
        except ImportError as error:
            raise ImportError(f"{role} needs the tvm_ffi package in the worker interpreter") from error
        module = tvm_ffi.load_module(str(path))
        if signature is not None:
            check_native_signature(signature, native_signature(module.get_function_metadata(symbol)), role)
        return exported_callable(module, symbol, entrypoint, role)

    def resolve_callable(self, source, entrypoint, role, signature=None):
        if source == "tvm_ffi":
            return self.native_callable(entrypoint, role, signature)
        if source == "installed":
            return installed_callable(entrypoint, role, self.directory)
        name, symbol = parse_entrypoint(entrypoint)
        return exported_callable(self.module(name), symbol, entrypoint, role)

    def stage_providers(self, selected, entrypoints):
        """Bind selected callables once per provider for this activation."""
        result = {}
        handles = {}
        for stage, slots in selected.items():
            for slot, provider in slots.items():
                if provider not in entrypoints:
                    continue
                if provider not in handles:
                    source, entry = stage_export(entrypoints[provider])
                    handles[provider] = self.resolve_callable(
                        source, entry, f"stage provider {provider} at {stage}.{slot}",
                        stage_signature(entrypoints[provider]),
                    )
                result.setdefault(stage, {})[slot] = handles[provider]
        return result


def stage_loader(load, release_root=None):
    """Adapt load(plan, stage_providers) to an ABI worker's load(plan) hook."""
    def load_selected(plan):
        entries = plan.get("options", {}).get("stage_entrypoints", {})
        selected = plan.get("stage_bindings") or {}
        providers = {}
        if any(provider in entries for slots in selected.values() for provider in slots.values()):
            # New catalogs pass the materialized directory. A worker may supply its
            # own directory to run against a catalog generated before that convention.
            root = os.environ.get("MUXRT_RELEASE_ROOT") or release_root
            if root is None:
                raise ValueError("stage_loader needs a materialized release root")
            providers = ReleaseModules(root).stage_providers(selected, entries)
        return load(plan, providers)

    return load_selected


def package_entrypoints(entry, options, selected):
    """Resolve the model and stage exports; import adapters in package attachment order."""
    module = options.get("package_module")
    entries = options.get("stage_entrypoints")
    adapters = [(role, *runner_adapter(role, options[role])) for role in RUNNER_ADAPTER_ROLES if role in options]
    release = ReleaseModules(entry.parent)
    providers = release.stage_providers(selected or {}, entries) if entries is not None else None
    # A release-local implementation and its factory must share Python types.
    # Dormant exports and installed handles do not own the embedded factory.
    local_stages = entries and any(
        isinstance(entries.get(provider), str)
        for slots in (selected or {}).values() for provider in slots.values()
    )
    if module or local_stages or any(source == "package" for _, source, _, _ in adapters):
        factory = getattr(release.module(module or entry.stem),
                          options["package_factory"] if module else "load_model")
    else:
        factory = load_module(entry).load_model

    if not callable(factory):
        raise TypeError(f"model factory in {entry} must be callable")
    implementations = []
    for role, source, entrypoint, config in adapters:
        attach = release.resolve_callable(source, entrypoint, role)
        implementations.append((attach, config))

    return factory, providers, implementations
