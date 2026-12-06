"""Import a trusted entry file as a package so its relative imports resolve beside it."""
import hashlib
import importlib.util
from pathlib import Path
import sys


# ABI 1 whole-runner adapters attach from the model outward.
RUNNER_ADAPTER_ROLES = ("task_runner", "speculative_decoding")


def stage_export(entry):
    """Return the source and module:function for one stage export."""
    if isinstance(entry, str):
        return "package", entry
    if (isinstance(entry, dict) and entry.keys() == {"source", "entrypoint"}
            and entry["source"] == "installed" and isinstance(entry["entrypoint"], str)):
        return "installed", entry["entrypoint"]
    raise ValueError("stage export requires a release module:function or an installed entrypoint")


class IncompatibleTarget(ValueError):
    """A well-formed package target does not support the probed device."""


class PlanInputMismatch(ValueError):
    """Raised by open before creating state when this plan cannot serve the input."""


class SessionBusy(ValueError):
    """Open can be retried after this instance releases the named peer session."""

    def __init__(self, reason, *, owner=None):
        super().__init__(reason)
        self.owner = owner


def load_module(path, *, source_identity=False):
    path = Path(path).resolve()
    name = f"_muxrt_plugin_{abs(hash(path))}_{path.stem}"
    source = path.read_bytes() if source_identity else None
    if source is not None:
        name += "_" + hashlib.sha256(source).hexdigest()
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path, submodule_search_locations=[str(path.parent)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        if source is None:
            spec.loader.exec_module(module)
        else:
            # External registration files can be replaced within one timestamp tick.
            exec(compile(source, str(path), "exec", dont_inherit=True), module.__dict__)
    except Exception:
        del sys.modules[name]
        raise
    return module
