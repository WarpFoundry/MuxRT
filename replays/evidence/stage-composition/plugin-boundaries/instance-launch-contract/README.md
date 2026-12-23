# Stage contracts at instance launch

Direct callers can supply a plugin and plan to the Rust instance loader. A regression configured a CPU stage to require worker-backed fixed memory and used a marker to detect a process start. Before the change the low-level loader reached the worker handshake. All three instance loading entry points now reject that provider, and also reject extra startup cases for an undeclared probe, before starting the worker. A CUDA alias regression exercises profile-cache lookup and calibration. Previously the lookup returned a cache miss for an incompatible plan. Both APIs now return the affected stage and its required backing. The package rules are shared with service and SDK placement. [Contract tests](../../../../../src/products/muxrt/tests/sdk_plan_contract.rs) · [Backing declarations](../../../../../docs/model-packages.md)

A worker can return application metadata together with its LOAD receipt. A worker without bounded snapshot staging formerly left a verified-input-snapshot flag in the published receipt. The host now removes that flag alongside the other checkpoint fields while preserving application metadata. Both service and SDK also rejected a missing stage export before the regression package factory ran. [Activation checks](../../../../../src/platform/crates/host/src/worker/activation.rs) · [Python entrypoint test](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/stage_entrypoints.py)

## Device and package checks

On an RTX 5060 Ti the loopback release registry offered two Qwen packages. Pinning the unmanaged provider reported an incompatible prefill slot. Automatic selection bound the provider for a fixed CUDA pool. The service and standalone SDK reproduced the same 12 expected tokens for a 93-token input. An Intel NPU graph ran within its reference tolerance, and a concurrent CPU replica handled the foreground request. The opaque pruned INT8 4B release matched the exact six frozen chat outputs and the top-128 next-token result. Its five warm chat calls had a median of 316.99 ms, compared with 323.34 ms in the archived run. [Device receipts and outputs](devices.json.gz)

## Four-model service regression

Generation, ASR, embedding and a two-class CUDA decision probe shared one GPU with the default interactive policy. ABBA and BAAB used four starts and 24 arrivals per role per executable. The compared builds selected the same releases, stage bindings, input corpus and fixed grants. The service reproduced the frozen results. Times run from scheduled arrival to completion and include time in the queue. [Raw traces](mixed.json.gz) · [Per-start measurements and the decisions at P95](mixed-comparison.json)

| Metric | Prior build | Current build |
| --- | ---: | ---: |
| asr P95 (ms) | 36.18 | 35.89 |
| decision P95 (ms) | 9.44 | 11.30 |
| embedding P95 (ms) | 10.81 | 12.89 |
| generation P95 (ms) | 370.19 | 370.55 |
| Generation tokens per active second | 363.92 | 362.91 |

The current build missed 0 audio deadlines. Its final mixed start reached 0/5 historical records across 378 matching starts. The validation code runs at startup. This mixed replay measures the complete service and does not isolate the cause of timing changes. [Historical comparison](mixed-history.json)

## Frozen language panels

The 0.8B, 4B and 8B short and long panels reproduced all 388 expected token sequences. The six decode rates and six end-to-end rates reached 4/12 historical highs. [Rates and references](language.json) · [Raw traces and worker receipts](language)

The Rust workspace passed 204 tests. The standalone SDK library passed 11 tests without the scheduler feature. The Python stage-export, result-encoder and activation replacement suites passed 14 tests. [Build identities and regressions](verification.json)
