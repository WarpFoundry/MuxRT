"""Resolve the package factory, runner adapters and selected stage handles at load time."""

from functools import cached_property
from hashlib import sha256
import importlib
import os
from pathlib import Path
import sys
from types import ModuleType

from runtime.extension import RUNNER_ADAPTER_ROLES, load_module, stage_export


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

    def installed_module(self, module, provider):
        # A package worker can put its script directory first on sys.path.
        # Check each parent before importing the next component.
        parts = module.split(".")
        for length in range(1, len(parts) + 1):
            name = ".".join(parts[:length])
            spec = importlib.util.find_spec(name)
            if spec is None:
                raise ModuleNotFoundError(f"installed stage provider {provider} requires module {name}")
            if spec.has_location and Path(spec.origin).resolve().is_relative_to(self.directory):
                raise ValueError(f"installed stage provider {provider} is shadowed by release module {name}")
        return importlib.import_module(module)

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
                    module, symbol = entry.split(":")
                    resolved = (self.installed_module(module, provider) if source == "installed"
                                else self.module(module))
                    implementation = getattr(resolved, symbol, None)
                    if not callable(implementation):
                        raise TypeError(
                            f"stage provider {provider} at {stage}.{slot} requires callable {module}:{symbol}"
                        )
                    handles[provider] = implementation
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
    adapters = [(role, options[role]) for role in RUNNER_ADAPTER_ROLES if role in options]
    release = None
    providers = None
    if entries is not None or module or any(a.get("source", "package") == "package" for _, a in adapters):
        release = ReleaseModules(entry.parent)
        if entries is not None:
            providers = release.stage_providers(selected or {}, entries)
        factory = getattr(release.module(module or entry.stem),
                          options["package_factory"] if module else "load_model")
    else:
        factory = load_module(entry).load_model

    if not callable(factory):
        raise TypeError(f"model factory in {entry} must be callable")
    implementations = []
    for role, adapter in adapters:
        spec = adapter["entrypoint"]
        name, symbol = spec.split(":")
        module = (importlib.import_module(name) if adapter.get("source") == "installed"
                  else release.module(name))
        attach = getattr(module, symbol, None)
        if not callable(attach):
            raise TypeError(f"{role} requires callable {spec}")
        implementations.append((attach, adapter.get("options", {})))

    return factory, providers, implementations
