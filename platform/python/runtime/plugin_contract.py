"""ABI 1 plugin declarations shared by catalog planning and worker activation."""


# ABI 1 whole-runner adapters attach from the model outward.
RUNNER_ADAPTER_ROLES = ("task_runner", "speculative_decoding")

# Every legacy declaration field and the contract it exports. The Rust twin is
# `plugin_core::legacy::ROLES`; tests/plugins/legacy_roles_parity.py keeps them equal.
LEGACY_ROLES = {
    "task_runner": {"contract": "task.runner", "needs_probe": False},
    "speculative_decoding": {"contract": "decode.verify", "needs_probe": True},
    "result_encoder": {"contract": "result.encoder", "needs_probe": False},
    "stage_entrypoints": {"contract": "stage.entrypoint", "needs_probe": False},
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
    if (isinstance(entry, dict) and entry.keys() in ({"source", "entrypoint"}, {"source", "entrypoint", "signature"})
            and entry["source"] in STAGE_EXPORT_SOURCES and isinstance(entry["entrypoint"], str)):
        if "signature" in entry and entry["source"] != "tvm_ffi":
            raise ValueError("only a tvm_ffi stage export can declare a signature")
        return entry["source"], entry["entrypoint"]
    raise ValueError("stage export requires a release module:function, an installed entrypoint "
                     "or a tvm_ffi library:function")


def stage_signature(entry):
    """The signature a release declared for a tvm_ffi stage export, or None."""
    return entry.get("signature") if isinstance(entry, dict) else None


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


def native_signature(metadata):
    """Parameter and return types of an exported function from its tvm-ffi `type_schema`.

    Returns `(params, returns)` as tuples of type names, or None when the library was built
    without metadata. A schema that is present but unreadable is an error, never a pass.
    """
    import json
    if metadata is None:
        return None
    try:
        schema = json.loads(metadata["type_schema"])
        named = schema["named_args"]
        return (tuple(p["type"] for p in named["params"]),
                tuple(r["type"] for r in named["return"]))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("native export has an unreadable type_schema") from error


def check_native_signature(declared, actual, role):
    """Reject a library whose exported signature differs from the one the release declared."""
    if declared is None:
        return
    if not keys_ok(declared):
        raise ValueError(f"{role} signature must be an object with params and returns lists of type names")
    wanted = (tuple(declared["params"]), tuple(declared["returns"]))
    if actual is None:
        raise ValueError(f"{role} declares a signature but the library exports no metadata; "
                         "build it with TVM_FFI_DLL_EXPORT_INCLUDE_METADATA=1")
    if actual != wanted:
        raise ValueError(f"{role} signature mismatch: library exports {list(actual[0])} -> {list(actual[1])}, "
                         f"release declares {list(wanted[0])} -> {list(wanted[1])}")


def keys_ok(declared):
    return (isinstance(declared, dict) and declared.keys() == {"params", "returns"}
            and all(isinstance(declared[k], list) and all(isinstance(t, str) for t in declared[k])
                    for k in ("params", "returns")))
