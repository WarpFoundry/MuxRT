"""ABI 1 plugin declarations shared by catalog planning and worker activation."""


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


def parse_entrypoint(entry):
    module, sep, factory = entry.partition(":") if isinstance(entry, str) else ("", "", "")
    if not sep or not factory.isidentifier() or not all(
        part.isidentifier() for part in module.split(".")
    ):
        raise ValueError("entrypoint must name a Python module and factory as module:function")
    return module, factory


def runner_adapter(role, declaration):
    if not isinstance(declaration, dict):
        raise ValueError(f"{role} requires a package or installed entrypoint")
    source = declaration.get("source", "package")
    if source not in ("package", "installed"):
        raise ValueError(f"{role} requires a package or installed entrypoint")
    entrypoint = declaration.get("entrypoint")
    parse_entrypoint(entrypoint)
    options = declaration.get("options", {})
    if not isinstance(options, dict):
        raise ValueError(f"{role} options must be an object")
    return source, entrypoint, options
