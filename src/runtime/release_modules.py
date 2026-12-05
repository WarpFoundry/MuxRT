"""Resolve a verified Python release's factory and adapters in one import namespace."""

from hashlib import sha256
import importlib
import os
from pathlib import Path
import sys
from types import ModuleType

from runtime.extension import load_module


class ReleaseModules:
    def __init__(self, directory):
        directory = Path(directory).resolve()
        initializer = directory / "__init__.py"
        if initializer.is_file():
            self.namespace = load_module(initializer)
        else:
            # Python caches submodules by qualified name, including across loads.
            name = f"_muxrt_release_{sha256(os.fsencode(directory)).hexdigest()}"
            if name not in sys.modules:
                package = ModuleType(name)
                package.__path__ = [str(directory)]
                sys.modules[name] = package
            self.namespace = sys.modules[name]

    def module(self, name):
        if name == "__init__":
            return self.namespace
        return importlib.import_module(f"{self.namespace.__name__}.{name}")

    def stage_providers(self, selected, entrypoints):
        """Import selected release callables before the model constructs its stages."""
        result = {}
        for stage, slots in selected.items():
            for slot, provider in slots.items():
                if provider in entrypoints:
                    module, symbol = entrypoints[provider].split(":")
                    implementation = getattr(self.module(module), symbol, None)
                    if not callable(implementation):
                        raise TypeError(
                            f"stage provider {provider} at {stage}.{slot} requires callable {module}:{symbol}"
                        )
                    result.setdefault(stage, {})[slot] = implementation
        return result


def package_entrypoints(entry, options, selected):
    """Resolve the model and stage exports; import adapters in package attachment order."""
    module = options.get("package_module")
    entries = options.get("stage_entrypoints")
    adapters = [options[role] for role in ("task_runner", "speculative_decoding") if role in options]
    release = None
    providers = None
    if entries is not None or module or any(a.get("source", "package") == "package" for a in adapters):
        release = ReleaseModules(entry.parent)
        if entries is not None:
            providers = release.stage_providers(selected or {}, entries)
        factory = getattr(release.module(module or entry.stem),
                          options["package_factory"] if module else "load_model")
    else:
        factory = load_module(entry).load_model

    def implementations():
        for adapter in adapters:
            name, symbol = adapter["entrypoint"].split(":")
            implementation = (importlib.import_module(name) if adapter.get("source") == "installed"
                              else release.module(name))
            yield getattr(implementation, symbol), adapter.get("options", {})

    return factory, providers, implementations()
