# Repository layout

| Directory | What lives here |
| --- | --- |
| [src/crates](../src/crates) | Rust workspace members. The scheduler is in [dispatch](../src/crates/dispatch), the CLI and SDK in [muxrt](../src/crates/muxrt), the shared protocol in [contracts](../src/crates/contracts), and host checkpoint storage in [host-state](../src/crates/host-state). |
| [src/runtime](../src/runtime) | Shared Python worker protocol, model package loading, session state, and cache management. |
| [src/runtime/planning](../src/runtime/planning) | The local catalog reads the release, checks plugin declarations and constructs device plans here. The worker imports the selected code and owns the live runner in [activation.py](../src/runtime/activation.py). |
| [src/plugins](../src/plugins) | Implementations for [devices](../src/plugins/devices), [speculative decoding](../src/plugins/decoding), [operators](../src/plugins/operators), [memory extensions](../src/plugins/memory), and [HTTP protocols](../src/plugins/http). |
| [src/native](../src/native) | The Intel NPU graph interface, and public headers. |
| [tools](../tools) | Build utilities, catalog generation, artifact publication, and the HTTP gateway. |
| [examples](../examples) | Runnable examples and sample model packages. |
| [tests](../tests) | Python tests for the scheduler, runtime, plugins, and integration. Shared [fixtures](../tests/fixtures) and archived [measurements](../tests/evidence) live alongside them. Rust unit and integration tests live with their crates. |
| [docs](.) | Deployment guides, architecture, and verification records. |

Run Cargo commands from the repository root. Run Python tests from the same directory by module name, for example `python3 -m tests.integration.batch`.

The root `plugins` symlink supports legacy paths for shared runtime and device plugins. Regenerate catalogs that reference former in-tree model workers using their external model package. New catalogs use the paths under `src/`. Downstream Rust path dependencies should point to `src/crates/muxrt`; native builds should use `-Isrc/native/include`.
