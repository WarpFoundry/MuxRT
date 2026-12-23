# Release resolution and target-only verification

## One package, two execution plans

The catalog builder read the deployed 8B package once while resolving its ordinary and speculative profiles. The package listed 14,926,607,407 bytes of code and model files. In control/candidate/candidate/control order, catalog generation took 7.57, 1.52, 1.53 and 3.01 seconds. The filesystem cache was left warm between starts. The first control is reported separately because its initial cache state was uncontrolled. After normalizing only the repository checkout prefix, all four complete catalogs had the same digest. These timings end at catalog emission. They exclude model loading and inference. [Catalog starts](catalog-times.json)

A separate regression counted file digests during one build for three placements. The resolver read the implementation once, produced three independent sets of limits and read it again after an on-disk update in the next build. Mutating the first plan's artifact metadata left the second plan intact. [Regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/local_stage_placement.py)

## One remaining output on the target

A release can supply a prefix verifier that preserves its graph width and masking. When one output token remains, the DSpark decoder submits the pending anchor directly to that verifier. The model retains its own cache and chooses the prediction. The worker returns the usual completed step. The final verification no longer contributes hypothetical proposals to acceptance statistics.

The 8B FP8 service ran 42 short-panel prompt rows per case, using the same resident plan settings, CPU affinity, physical grant and source checkpoint in four independent starts. Each start exercised 126 requests after warmup. The controls used decoder source from `d2b1d90` and the candidates used `f88bbdb`. Every returned sequence matched the frozen prefix.

| Case | Control median, ms | Candidate median, ms | Proposals per candidate request |
| --- | ---: | ---: | ---: |
| Output cap 1 | 54.65 | 54.60 | 0 |
| Output cap 2 | 86.18 | 80.27 | 0 |
| Explicit stop on the first token | 54.63 | 54.68 | 0 |

Each control proposed 22 tokens on the second case, with room for only one further output after prefill. Eliminating that draft reduced pooled median request latency by 6.86%. The one-token cases show little change in either direction. [Per-start medians and counts](terminal-times.json) · [Request samples](terminal.json.gz)

## Reproduction

For the catalog comparison, use the same local deployment with two rows selecting the same package path and its `ar` and `dspark` profiles. Run `tools/catalog.py --deployment "$DEPLOYMENT"` from each checkout with a fixed inventory through `MUXRT_DEVICE_INVENTORY`. Time process startup through successful output, keep all returned plans and compare normalized catalogs.

For the device comparison, use the original associative-rank short and long 8B packages. Materialize a separate release for each arm using the [release fixture](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/release_files.py) to replace just `dspark.py` with the corresponding version of [the decoder](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/plugins/llm/decoding/dspark.py). Retain all other release files. Set `TMPDIR` to a local filesystem with adequate space for the model. Pin both workers to CPUs 0–7.

```sh
python3 -m replays.benchmarks.stage_composition.dflash_terminal target/release/muxrt \
    "$CONTROL" "$CANDIDATE" "$SHORT_REFERENCE" "$OUT/terminal.json" --control-may-draft
python3 -m replays.benchmarks.stage_composition.panel "$CANDIDATE" "$SHORT_REFERENCE" \
    target/release/muxrt "$OUT/8b-short.jsonl.gz" --tokens 64 \
    --stop-id 151645 --stop-id 151643 --worker-cpus 0 1 2 3 4 5 6 7 --record-slices \
    --receipt "$OUT/8b-short-receipt.json"
```

## Other model families and device ownership

The four-model replay used the same generation, speech, embedding and decision releases as the previous control. It completed twelve scheduled arrivals per role over two starts, with zero speech misses against the 120 ms deadline. Pooled arrival-to-completion P95 was 38.01 ms for speech, 372.79 ms for generation, 12.94 ms for embedding and 13.07 ms for decision. The final start reached zero of the five archive records. On the full 73-utterance speech corpus, both target configurations reproduced the same output hashes and retained their fixed grants. The faster speech configuration had median latencies of 20.60 and 21.86 ms versus the 19.83 ms archive best. [Four-role comparison](mixed-rates.json) · [Full speech comparison](speech-rates.json)

The 3B Omni Thinker bound audio, vision and text stages in one CUDA worker. Image, audio and combined inputs matched the earlier installed-provider run at 10, 18 and 11 tokens, with the same device grant. The interleaved image and audio requests again overlapped and returned their isolated outputs. The compiled Intel NPU denoiser completed three steps through the SDK and shared service, and resumed after an input boundary with the same output. Measured NPU busy deltas were 4,098 and 4,257 µs. This replay ran as the regular user's UID in a disposable offline container with the render group and accelerator node passed through. The original node permissions stayed in force. [Omni requests and bindings](omni.json) · [NPU outputs and grant](npu.json)

The Rust workspace passed 210 tests. The standalone SDK passed 22 with default features disabled, and its normal dependency tree excluded the machine dispatcher. Python checks covered plugin binding, replacement failure and late replies, package identity, multi-queue placement, and the optional DSpark target reference.

The same two catalog profiles also ran through real shared-service admission. The speculative profile held 15,360 MiB of CUDA memory and 2,048 MiB of host memory. Starting the ordinary profile produced a CUDA shortfall of 14,869 MiB and a `skipped_capacity` receipt. The first worker kept its PID and reservation and returned the same two reference tokens before and after the attempted start. This exercises the separation between a shared release identity and an instance's private resource grant. [Admission receipt](grants.json) · [Service replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/integration/shared_release_grants.py)

## Full generation panels

All 388 outputs matched under the original input lengths, six deployment profiles and stop policies. Five of the twelve measured decode and end-to-end rates reached their previous matched archive highs on the first qualification run. The 0.8B and 4B decoding implementations were unchanged. Their small fluctuations do not measure the DSpark change. On the 8B long panel, six final-anchor turns avoided 84 proposals across 64 requests while keeping 2,660 target verifications. The 8B short panel contained no such terminal turn and its proposal count stayed at 8,646. The default deployment selection remains unchanged. [Historical highs and deltas](language-report.json) · [Counterbalanced 8B starts and counts](repeats.json)
