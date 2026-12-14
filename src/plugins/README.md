# Plugins

Plugin units are grouped by what they serve:

| Directory | Units | Serves |
| --- | --- | --- |
| `devices/` | `cuda`, `host`, `intel_npu`, shared CUDA graph and paged attention helpers | one hardware provider each, every model type |
| `llm/` | `execution`, `decoding`, `operators`, `transformers` | Native token scheduling, optional decoding strategies, kernels and the optional checkpoint adapter |
| `common/` | `memory`, `tasks`, `transport` | capabilities shared by every model type |
| `protocols/` | `native`, `openai`, `anthropic` | HTTP request and response adapters |

A unit's ID follows its directory (`llm.decoding`, `protocols.openai`), and its package is `plugins.<group>.<unit>`. The group is only for readers: the manifest's `model_types` decides which model types a unit serves.

Each directory here that has a `muxrt-plugin.json` is a plugin unit. The manifest gives the unit's ID, the `plugins.*` package it owns, the modules it exports, every module outside its package that it imports, its native sources its `model_types` and, for device units, its provider entry. `model_types` lists the model types the unit serves, each taken from the product vocabulary in `src/products/muxrt/composition.json`, or is `["*"]` for a unit that serves every type.

A unit may import `plugin_sdk` and the declared exports of other units. It may not import `runtime.*` or another unit's private modules. A device unit's Rust crate in `native/` links only platform crates other than `muxrt-host`, and its device-specific C++ stays in `native/` as well.

A plugin is part of a distribution only when the product composition (`src/products/muxrt/composition.json`) lists its ID. To add one, create the unit with its manifest and add the ID to the composition. A new model type also goes into the composition's `model_types`. Rules: [repository layout](../../docs/repository-layout.md#three-layers).
