# Scheduling a deployment with a cooperative time slice

One deployment file selected a local Whisper package with a 42 ms cooperative budget. The shared service and standalone Rust SDK loaded it on the RTX 5060 Ti. Both returned the same 23 tokens and transcript as the frozen reference. The service used one encoder turn and one 23-token decoder turn. The receipt records the selected stage implementations and the 936 MiB CUDA and 1,040 MiB host grants. The token cap belongs to the speech release. The deployment sets a machine scheduling budget in milliseconds that the worker can consult at its yield points. [Service and SDK receipt](whisper.json) · [Deployment format](../../../../../docs/deployment.md)

The entry-point regression covers omission of the budget, explicit deployment values, invalid values, and a CLI override that preserves the plan identity. Release-index tests cover native and mixed resolution. Six Python checks exercised selective imports, nested workers, and activation ownership. The Rust workspace passed 185 tests and the SDK-only build passed 20. The physical Intel NPU ran the three-step denoiser fixture through the service and SDK. A separate startup failed admission with a 45 MiB shortfall while the resident peer returned its original output under its original grant. [Entry-point regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/runtime/deployment_slice.py) · [Release index](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/integration/release_index.py) · [NPU fixture](npu.json) · [Admission and peer receipt](npu-denial.json)

The CUDA replacement check reused the plan and request ID after a timed-out worker exited. The retired result was 6. Its replacement returned 14, then 18 on a follow-up, and released its grant on stop. [Worker and grant identities](replacement.json)

## Four models on one GPU

Generation, speech, embedding and decision shared the GPU. Each arm used one fresh service start, six coincident arrivals per task, CPU affinity 0–7 and the same 42 ms deployment setting. Both passed cancellation, retained fixed grants, matched isolated results and met the 120 ms audio target. Only the Whisper cap and its release identity differed. Timing is per-arm observation. The earlier crossover included two starts per arm and the independent speech corpus and delayed-arrival decision runs. [Current traces](mixed.json.gz) · [Crossover and corpus](../stream-allowance/README.md)

| Whisper decoder cap | ASR P95 ms | Decision P95 ms | Embedding P95 ms | Generation P95 ms | Active generation tok/s | Worst audio lag ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 (default) | 33.40 | 10.87 | 12.64 | 367.94 | 361.68 | 33.40 |
| 24 | 29.12 | 10.77 | 11.81 | 363.63 | 364.57 | 29.12 |

The default arm reached 0/5 individual records across 198 distinct prior starts of this workload. The historical winners can come from different starts. The wider speech release remains opt-in for isolated speech. [Historical values and source runs](mixed-history.json)

## Isolated language panels

All 388 requests matched the frozen outputs across the six 0.8B, 4B and 8B short and long panels. The shipped controller attained 0/12 historical throughput highs. Each panel verified the previous release revision, bindings, fixed grant, device and CPU affinity before timing. The GPU workloads ran serially. Independent NPU and CPU functional checks ran on the same host during parts of the campaign. [Per-panel rates and historical sources](language-report.json) · [Controller and SDK hashes](summary.json)

To reproduce the 4B long activation, assemble the same release files from the packed-gate long package with the [qualified manifest](4b-long-manifest.json.gz) decompressed as `muxrt_model.json` in a separate directory. It includes the qualified startup inputs. The [panel receipt](language/4b-long-receipt.json) gives the expected revision and warmup outputs. The [panel runner](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/panel.py) accepts that receipt via `--match-activation`.
