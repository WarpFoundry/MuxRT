"""Import a trusted entry file as a package so its relative imports resolve beside it."""
import importlib.util
from pathlib import Path
import sys


class IncompatibleTarget(ValueError):
    """A well-formed package target does not support the probed device."""


class PlanInputMismatch(ValueError):
    """Raised by open before creating state when this plan cannot serve the input."""


class SessionBusy(ValueError):
    """Open can be retried after this instance releases the named peer session."""

    def __init__(self, reason, *, owner=None):
        super().__init__(reason)
        self.owner = owner


def load_module(path):
    path = Path(path).resolve()
    name = f"_muxrt_plugin_{abs(hash(path))}_{path.stem}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path, submodule_search_locations=[str(path.parent)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        del sys.modules[name]
        raise
    return module
