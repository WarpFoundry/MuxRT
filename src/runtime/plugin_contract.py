"""ABI 1 plugin declarations shared by catalog planning and worker activation."""


# ABI 1 whole-runner adapters attach from the model outward.
RUNNER_ADAPTER_ROLES = ("task_runner", "speculative_decoding")

# Every legacy declaration field and the contract it exports. The Rust twin is
# `plugin_core::legacy::ROLES`; tests/plugins/legacy_roles_parity.py keeps them equal.
LEGACY_ROLES = {
    "task_runner": "task.runner",
    "speculative_decoding": "decode.verify",
    "result_encoder": "result.encoder",
    "stage_entrypoints": "stage.entrypoint",
}


STAGE_EXPORT_SOURCES = ("installed", "tvm_ffi")


def stage_export(entry):
    """Return the source and entrypoint for one stage export.

    A bare string is a release module:function. `installed` names a module in
    the worker interpreter. `tvm_ffi` names a native library in the release and
    one function it exports through the tvm-ffi C ABI, as `path/lib.so:function`.
    """
    if isinstance(entry, str):
        return "package", entry
    if (isinstance(entry, dict) and entry.keys() == {"source", "entrypoint"}
            and entry["source"] in STAGE_EXPORT_SOURCES and isinstance(entry["entrypoint"], str)):
        return entry["source"], entry["entrypoint"]
    raise ValueError("stage export requires a release module:function, an installed entrypoint "
                     "or a tvm_ffi library:function")


def parse_native_entrypoint(entry):
    library, sep, symbol = entry.rpartition(":") if isinstance(entry, str) else ("", "", "")
    parts = library.split("/")
    if (not sep or not symbol.isidentifier() or not library.endswith(".so")
            or library.startswith("/") or "" in parts or ".." in parts):
        raise ValueError("tvm_ffi entrypoint must name a release-relative .so file and function as path/lib.so:function")
    return library, symbol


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
