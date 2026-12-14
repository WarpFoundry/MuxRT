# Platform crates

These crates are the platform layer of MuxRT. They know no device vendor and link no plugin.

| Crate | Role |
| --- | --- |
| [plugin-core](plugin-core) | Plugin manifests, contracts and composition planning. |
| [contracts](contracts) | The shared plan, worker and wire protocol. |
| [host-state](host-state) | Host checkpoint storage. |
| [instance-batch](instance-batch) | Per-instance compatibility, ordering and work-limited batch proposals. |
| [dispatch](dispatch) | The request queue, deadline policy, routing and grant accounting. |
| [device-api](device-api) | The `DeviceProvider` trait that device plugins implement, plus the process-wide registry they are installed into. |
| [muxrt-host](host) | The host runtime: resolver, executor, CLI and SDK internals. It dispatches to installed providers and never names a family. |

Device crates live in their plugin units under [plugins](../../plugins). The `muxrt` crate that ships them lives in [src/products/muxrt](../../products/muxrt). The rules are listed in [repository layout](../../../docs/repository-layout.md#three-layers) and enforced by `tests/boundaries/layers.py`.
