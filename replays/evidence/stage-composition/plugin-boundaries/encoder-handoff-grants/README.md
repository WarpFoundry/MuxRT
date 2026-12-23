# Memory-aware yield routing and release-selected speech boundaries

The machine scheduler decides which active instance to signal. Each model package decides where it can stop, which state a session must retain, and how it can resume. The controller for the final runs has SHA-256 prefix `0d227d89`. The preceding controller has prefix `9827ddc2`.

## An idle replica must be able to open the request

An idle elastic replica with a free session slot could suppress a yield even when its physical domain had too little memory for a new request. The scheduler now checks the incremental session and workspace, cold resident and startup memory, or calibration memory as applicable. A warm fixed replica already owns its peak. The same memory-fit helper serves the interactive policy's warm-route comparisons.

A service test held a CPU session open while a background CUDA worker processed eight steps. At a CPU-domain budget of 130 MiB the second CPU request was one MiB short. Both controllers routed the foreground request to CUDA. The previous background worker completed all eight steps before the foreground could run. The updated one yielded after step one and resumed the remaining seven. At 131 MiB the CPU replica admitted the request and the GPU worker completed all eight steps in one turn. A Rust regression also covers cold startup workspace. [Service replay](elastic.json) · [Admission test](../../../../../src/platform/crates/dispatch/tests/admission.rs)

The fixed-memory regression ran 36 mixed calls with a GPU embedding model and two real Intel NPU classifiers. Each classifier held a 113 MiB grant on shared host memory. A second launch one MiB below the combined peak failed in both SDK and service, with the existing worker still serving. Two competing SDK launches into a one-instance budget also produced one admission and one denial. [Placement, receipts and outcomes](fixed-devices.json)

## Package-owned encoder handoffs

The Whisper release builder accepts ordered offsets into the model's actual encoder depth. Offset zero follows the audio frontend and input convolutions. Offset two follows the first two encoder layers. The package captures consecutive graph segments during startup. On a live yield request it saves the captured activation into session-owned storage and reports the committed work since the previous yield. On resume it restores that session's activation. Existing one-offset releases retain their declaration.

| CUDA validation | Result |
| --- | --- |
| State ownership | Three completed encodings matched 13,824,000 cross-attention tensor elements exactly for each tested layout (offsets 0 and 2, or 1 and 3). A fourth session was cancelled while suspended. [Tensor replays](screen/encoder-states.json.gz) |
| Foreground response | Four alternating service starts scheduled a decision 1–8 ms after speech admission. Across 64 arrivals per arm, decision p95 changed from 5.30 to 4.45 ms, and queue p95 from 3.86 to 3.11 ms. Speech p95 changed from 28.51 to 28.40 ms. Seven requests actually yielded at the new frontend boundary. [Timing summary](offset-summary.json) · [Traces](offsets.json.gz) |
| Dispatcher attachment | The instance exposes whether a live yield channel exists. With no channel, the package can enqueue consecutive segments on the same CUDA stream. For four detached inputs the two-boundary implementation went from two explicit polling fences per input to zero, with all 18,432,000 cross-attention elements equal. With a channel attached both boundaries still yielded and resumed correctly. [Device checks](final/device-boundaries.json) |
| Public entry points | The final release gave identical full outputs through the offline SDK and through the service with and without the channel. Both service modes had identical bindings and fixed grants. A persistent SDK completed three requests per release without allocator diagnostics at the reply boundaries. After exit, PyTorch emitted nine captured-allocation cleanup warnings for the control and ten for the candidate. Both processes exited successfully. [Entry points](final/entrypoints.json) · [SDK lifetime check](final/sdk-lifetime.json) |

The 73-utterance LibriSpeech corpus ran through four alternating starts per comparison with complete output hashes, token counts and stop reasons checked. With two boundaries, the control with polling fences had median latencies of 22.69 and 21.56 ms. Omitting detached polling fences gave 22.42 and 21.63 ms. The fence reduction is verified, while the latency ranges overlap. One of the two final starts reached the preceding archive best of 21.80 ms. [First comparison](screen/corpus-history.json) · [Final comparison](final/corpus-history.json) · [Final corpus rows](final/corpus.json.gz)

## Fixed placement carried by the release

The first two-boundary release passed with the benchmark's explicit 384 MiB outside-pool partition. Starting that package using only its declaration exposed a real failure. Its inherited 224 MiB partition produced 950 MiB of driver usage against a 936 MiB grant, so the SDK refused to start. The updated release declares 384 MiB for allocations outside the pool. Its total grant remains 936 MiB GPU and 1,040 MiB host. The private pool backs 416 MiB and the driver reported 790 MiB in both attached and detached service runs. Package authors can override the partition for another measured configuration. [Failed and successful receipts](package-default/partition.json) · [SDK and both service modes](package-default/entrypoints.json)

A loopback HTTP index published the whole and segmented releases successively. With unchanged deployment intent, the previous release remained eligible while cached. After the new revision was explicitly preloaded, a fresh service selected it, bound its stages and reproduced the complete speech output. The partition changed from 192 to 384 MiB while the aggregate grant stayed fixed. The independently selectable package is installed locally as `Whisper-Interactive-Encoder-0-2`. [Index, bindings and grants](package-default/cloud.json) · [Installed package replay](package-default/installed.json)

With only the release default, both 73-utterance starts reproduced the preceding full output signatures. The start medians were 22.24 and 21.54 ms against a preceding best of 21.56 ms. The faster start set a record, while the other missed. In the two final four-model starts, ASR p95 was 33.47 and 34.54 ms, embedding p95 was 13.30 and 8.54 ms, and decision p95 was 13.45 and 8.07 ms. Generation delivered 361.89 and 363.89 tokens/s. Both starts held all grants, preserved the measured outputs, and met every audio deadline. Neither reached any of the five records from the preceding 144 comparable starts. [Corpus](package-default/corpus-history.json) · [Four-model gates](package-default/mixed-history.json) · [Service traces](package-default/mixed.json.gz)

## Frozen language gates and explicit-partition GPU comparison

Both four-model GPU starts with the explicit partition preserved all fixed grants, cancellation, the isolated speech, decision and generation results, and the control embedding values. ASR p95 was 30.52 and 34.51 ms against a 120 ms target. Decision p95 was 13.72 and 7.51 ms, and embedding p95 was 14.64 and 14.75 ms. Neither start reached any of the five historical records across 142 preceding comparable starts. The worst embedding request in one start overlapped generation prefill for 7.31 ms. In the other start it overlapped the speech frontend for 7.47 ms. The two-boundary release remains an explicit selection. [Record sources and tail attribution](final/mixed-history.json) · [Final traces](final/mixed.json.gz) · [Eight screening and crossover starts](screen/mixed.json.gz)

A separate device experiment captured five segments, timed them with CUDA events, and compared all 4,608,000 cross-attention elements with the unsegmented model. Across 80 warm replays the median log-Mel and input-convolution intervals were 0.102 and 0.226 ms. The two pairs of encoder layers took 2.572 and 2.571 ms. Eight replays spaced two seconds apart gave 0.151, 0.228, 2.551 and 2.555 ms respectively. These timings exclude service ingress and host-side preparation. The 7.47 ms mixed-service overlap uses a broader clock boundary and includes other work. [Raw device intervals](final/encoder-intervals.json.gz) · [Device benchmark](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/whisper_encoder_intervals.py)

All 388 generated sequences matched across the six frozen 0.8B, 4B and 8B short and long panels on the updated scheduler. Its twelve decode and end-to-end rates were between 0.003% and 0.172% below the corresponding historical bests. [Per-panel comparisons](language-report.json) · [Traces and activation receipts](language)

The Rust workspace passed 181 tests, the scheduler-free build passed 20, and the Python activation, channel, framing and plugin suites passed 23 tests.

## Reproduction

Build the release controller and the `stream_input` example. Use the [resident Whisper model and token-graph provider](../speech-token-stage/README.md). The upstream architecture, weights, graph provider and inference interpreter are inputs to the package builder.

```sh
python3 -m replays.benchmarks.stage_composition.whisper_package "$source" "$release" \
  --encoder waveform-graph --encoder-boundary 0 --encoder-boundary 2 \
  --architecture "$architecture" --decoder-graph "$token_graph" --decoder-turn-steps 4 --report-once
"$worker" replays/benchmarks/stage_composition/whisper_encoder_states.py \
  "$release" "$wav" detached.json --detached
"$worker" replays/benchmarks/stage_composition/whisper_encoder_states.py \
  "$release" "$wav" connected.json
"$worker" replays/benchmarks/stage_composition/whisper_encoder_intervals.py \
  "$release" "$wav" intervals.json --split 2
taskset -c 0-7 python3 -m replays.benchmarks.stage_composition.whisper_arrivals \
  "$single_cut" "$release" "$wav" "$worker" target/release/muxrt offsets.json --asr-outside-pool-mib 384
```

For the CPU-capacity crossover, run `replays.scheduler.replica_yield.run(binary, worker, 2, cpu_capacity=mib)` at 130 and 131 MiB with each controller. The [preceding qualification](../../worker-pipe/activation-frames/README.md) identifies the frozen four-task workload and language panels.
