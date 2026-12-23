# Provider readiness and interactive scheduling

The model release selects its stage implementations and startup probes. The resolver checks the combination against the device before worker activation. An incompatible target can be skipped in favor of a compatible one. The worker acknowledges the selected bindings and runs each selected provider's probe once, including providers shared by multiple slots. A single opaque forward still uses the original package interface. The service and offline SDK use the same contract. [Architecture and ownership](../../../../../docs/multi-model-execution.md) · [Stage contract](../../../../../src/platform/crates/contracts/src/stage_composition.rs) · [Service and SDK fixture](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/stage_entrypoints.py)

## Frozen generation workloads

All six service replays used the same release binary, batch one, the original stop rules and the same worker CPU affinity. Each request reproduced its reference input and output token IDs. Decode throughput counts tokens after the first generated token over decode time. Request throughput counts all generated tokens over total request time. The archive comparison checks each metric against the highest previously recorded matching trace independently. Throughputs are pooled observations from one release start per panel. Cold startup is recorded in the receipts.

| Model and selected providers | Panel | Requests | Decode tok/s | Request tok/s | Gain over historical best, decode / request tok/s |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.8B MTP, packed snapshot | Short | 48 | 372.73 | 336.58 | +1.02 / +0.64 |
| 0.8B MTP, packed snapshot | Long | 128 | 367.07 | 351.73 | +1.70 / +1.61 |
| 4B XPress, graph-owned selection and rounded gate | Short | 42 | 249.93 | 219.14 | +0.69 / +0.51 |
| 4B XPress, graph-owned selection and rounded gate | Long | 64 | 124.64 | 119.52 | +0.35 / +0.31 |
| 8B DSpark, wide candidate ranking | Short | 42 | 217.15 | 187.95 | +0.70 / +0.46 |
| 8B DSpark, wide candidate ranking | Long | 64 | 112.23 | 105.38 | +0.24 / +0.27 |

The independent historical thresholds, per-request pairs and controller checksums accompany the replays. The local deployment names resolve to the revisions recorded at inference. [Comparison](suite-report.json) · [Traces and receipts](suite) · [Installed deployments](deployments.json)

The 8B release selects its ranking tile independently of the projection, cache and prefill stages. The crossover ran the 32-row and 128-row kernels in both orders. The 4B gate is confined to the captured verifier. The worker builds one 128 KiB BF16 SiLU table per device for that binding and retains the eager activation rounding before multiplication. A previous arithmetic implementation matched the text outputs but differed on 508 small BF16 values. Its traces are retained as rejected experiments. The replacement passed both multiplication checks across all 65,536 BF16 encodings, including nonfinite values. Two interleaved service requests reproduced their reference tokens, honored an explicit stop, and released the grant on unload. [Ranking crossover](ranking-crossover.json) · [Rejected gate traces](suite/screens/rejected-gate) · [Session isolation and teardown](xpress-sessions.json)

## Four tasks on one GPU

The interactive prefill provider checks the worker's urgent hint after each complete model layer. The ordinary time-budget check still uses groups of four layers. The machine scheduler consumes the existing progress receipt. With an asserted hint and a long time budget, three interleaved requests yielded after layers 1 through 23. Each reproduced all 50 reference tensors and its final output. Releasing an unfinished request freed its partial state. [Interactive boundaries](interactive-prefill-states.json) · [Grouped boundaries](prefill-states.json)

Six arrivals each of generation, speech, embeddings and decision work shared the same GPU with fixed grants. The following table gives scheduled-arrival-to-completion P95 and generation throughput during active service. In a six-request sample the reported P95 is the slowest request. Each historical record was selected from 23 distinct matched starts. Different metrics can have different winning starts.

| Metric | Grouped prefill | Installed interactive prefill | Previous best |
| --- | ---: | ---: | ---: |
| Speech P95, ms | 54.58 | 52.69 | 50.56 |
| Generation P95, ms | 391.04 | 388.63 | 387.00 |
| Embedding P95, ms | 16.65 | 9.96 | 9.02 |
| Decision P95, ms | 12.97 | 6.60 | 8.29 |
| Generation active tok/s | 353.03 | 358.25 | 356.02 |

All six speech requests met the 120 ms target. Outputs matched the isolated workloads, cancellation succeeded and the fixed grants held. One experimental interactive start achieved all five historical records. The separately installed release achieved two. In its slowest generation request, 51.21 ms elapsed before the first dispatch, overlapping speech, embedding and decision work. Showing each start preserves this variation. [Installed replay](mixed.json.gz) · [Historical comparison](mixed-history.json) · [Crossover](prefill-yield-crossover.json) · [Grouped baseline](bulk-mixed-history.json)

## Hardware and lifecycle

On the Intel NPU the physical queue and an externally registered alias completed three denoising steps and produced identical latents. The alias also ran through the offline SDK. The CUDA Omni Thinker matched its isolated image, audio and combined outputs and preserved interleaved session state. A late reply from a timed-out CUDA worker could not advance the replacement or release its fixed grant. [NPU](npu.json) · [Omni](omni.json) · [Worker replacement](retired-worker.json)

Run the archive checks from the repository root. The mixed check returns a failure for the three remaining latency gaps.

```sh
results=replays/evidence/stage-composition/plugin-boundaries/provider-readiness
python3 -m replays.benchmarks.stage_composition.whole_release_report --runs "$results/suite" --prior-archive replays/evidence --require-highs
python3 -m replays.benchmarks.decoder_contention.historical_rates replays/evidence "$results/mixed.json.gz" --require-highs
```
