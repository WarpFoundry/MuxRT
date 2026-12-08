# Products

A product composes the platform and a chosen set of plugins into something that ships.

[muxrt](muxrt) is the MuxRT distribution:

- [composition.json](muxrt/composition.json) lists the shipped plugin units by manifest ID and the `model_types` vocabulary that their manifests may use. The tools in [tools](muxrt/tools) resolve it through the manifests with [composition.py](muxrt/tools/composition.py). `for_model_type` returns the units that serve one model type.
- The `muxrt` crate re-exports the host SDK and installs the built-in device crates. Rust embedders call `muxrt::install_builtin_devices()` once before loading a catalog. The call also registers [tools](muxrt/tools) as the adapter tool directory the host launches (`MUXRT_CATALOG_TOOL` overrides it). The `muxrt` and `edge` binaries already do.
- [tools](muxrt/tools) holds the Python adapter tools: catalog generation, device binding, publication, the HTTP gateway and native build helpers.
- [examples](muxrt/examples) holds runnable sample packages. The minimal linear package used by tests lives in [tests/fixtures/linear](../../tests/fixtures/linear).
- [tests](muxrt/tests) holds the SDK integration tests and the manifest and composition checks.

Rules: [repository layout](../../docs/repository-layout.md#three-layers).
