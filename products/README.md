# Products

A product composes the platform and a chosen set of plugins into something that ships.

[muxrt](muxrt) is the MuxRT distribution:

- [composition.json](muxrt/composition.json) lists the shipped plugin units by manifest ID and the `model_types` vocabulary that their manifests may use. The tools in [tools](../tools) resolve it through the manifests with `tools/composition.py`. `for_model_type` returns the units that serve one model type.
- The `muxrt` crate re-exports the host SDK and installs the built-in device crates. Rust embedders call `muxrt::install_builtin_devices()` once before loading a catalog. The `muxrt` and `edge` binaries already do.
- [tests](muxrt/tests) holds the SDK integration tests and the manifest and composition checks.

Rules: [repository layout](../docs/repository-layout.md#three-layers).
