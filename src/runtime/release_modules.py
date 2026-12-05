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
