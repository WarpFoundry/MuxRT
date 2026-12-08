# Plugins

Each directory here that has a `muxrt-plugin.json` is a plugin unit. The manifest gives the unit's ID, the `plugins.*` package it owns, the modules it exports, every module outside its package that it imports, its native sources and, for device units, its provider entry.

A unit may import `plugin_sdk` and the declared exports of other units. It may not import `runtime.*` or another unit's private modules. A device unit's Rust crate in `native/` links only platform crates other than `muxrt-host`, and its device-specific C++ stays in `native/` as well.

A plugin is part of a distribution only when the product composition (`products/muxrt/composition.json`) lists its ID. To add one, create the unit with its manifest and add the ID to the composition. Rules: [repository layout](../../docs/repository-layout.md#three-layers).
