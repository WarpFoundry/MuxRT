# Embedding graph capture as a release capability

The RTX 5060 Ti ran one controller build and three final BGE releases. The unchanged default returns a CUDA result. One optional provider captures the result copy into pinned host memory. Another captures both the staged input copy and the result copy. Only the release and worker know the graph shapes and buffer lifetimes. The Rust scheduler and client protocol have the same execution path for all three.

## Verification

Across sixteen service starts, all nine shapes produced identical full response hashes in all 5,760 timed requests. Those shapes include short text, a single long input and batches around the conditional CLS projection threshold. The final three configurations each ran twice and repeated all nine checks through an independent offline SDK activation. The service reserved 1,824 MiB on the GPU and 1,088 MiB on the CPU for each embedding instance. [Service samples and receipts](service.json.gz) · [Per-start request medians in ms, in fixture order](service-timings.json)

Each of the six stage tests alternated three short inputs for 324 calls, including warmups. Maximum absolute error against eager output was 9.32e-8 or smaller. Each provider selecting pinned output accounted for 995,328 input bytes and 2,654,208 output bytes. An oversized input went through the eager path. Interleaved, resumed and cancelled sessions exercised shared graph buffers with distinct inputs. Each final optional provider exited cleanly on both EOF and UNLOAD, without an allocator warning. [Stage measurements](graph-replays.json.gz) · [Stage medians and completed transfer counts](graph-summary.json) · [Session and retirement receipts](worker-lifecycle.json)

## Four workloads sharing one GPU

Each start ran six simultaneous arrivals per role, so each per-start P95 is the slowest request for that role. The final ABBA crossover changed the embedding package. The generation, speech and decision plan revisions, frozen outputs, CPU affinities and four fixed grants matched. All 24 speech chunks met the 120 ms deadline in the final crossover. The first of the ten exploratory starts missed one speech deadline (166.49 ms). An intermediate default embedding release set an exploratory P95 of 6.26 ms on one start. All screen runs are included below.

| Metric | Device result, two starts | Both copies captured, two starts | Best across 78 earlier starts |
| --- | ---: | ---: | ---: |
| Speech P95, ms | 30.27 / 37.00 | 38.25 / 40.59 | 29.23 |
| Generation P95, ms | 365.43 / 371.39 | 373.80 / 376.61 | 364.82 |
| Embedding P95, ms | 9.84 / 10.12 | 11.96 / 14.34 | 7.29 |
| Decision P95, ms | 9.33 / 10.42 | 5.65 / 14.63 | 5.61 |
| Generation active tok/s | 363.68 / 363.11 | 362.71 / 360.71 | 365.51 |

The isolated three-row encoder took 777.3 and 776.6 μs through host consumption with a device result. Capturing both transfers reduced those medians to 769.7 and 770.1 μs. In the second mixed start with this provider, 7.56 ms of the slowest embedding request's wait overlapped generation prefill. A package-local improvement did not lift the mixed-workload performance records. Both pinned providers remain opt-in. Journal state comes from the running service. A separate instrumented start confirmed that workload matching excludes traced runs from ordinary comparisons. [Four final runs](mixed-final.json.gz) · [All ten exploratory runs](mixed-screen.json.gz) · [Recorded journal-enabled start](mixed-journal.json.gz) · [Tail attribution and rate checks](mixed-summary.json) · [Frozen comparison sources](frozen-records.json)

## Reproduction

Use the BGE architecture and compatible worker from the row-turn reference package. Build each copy on the same filesystem as the source weights. Omit the final option for the default and repeat with `--graph-io host-result` and `--graph-io round-trip` for the two providers.

```sh
python3 -m replays.benchmarks.stage_composition.embedding_package \
  "$source" "$release" "$architecture" --shape 4 32 --row-shape 4 352 \
  --cls-min-positions 2048 --shared-tokenizer --yield-after-prepare
python3 -m replays.benchmarks.stage_composition.embedding_latency \
  "$release" "$worker" target/release/muxrt service.json --repeats 40 \
  --extended-shapes --sdk target/release/examples/stream_input
"$worker" -m replays.benchmarks.stage_composition.embedding_graph_replay \
  "$release" graph-replay.json --repeats 100
```

For the mixed comparison reuse the prior [coincident workload and worker placement](../../worker-pipe/stream-turn/README.md). Use the same generation, speech and decision plans, switch only the embedding package, and run the trials serially. The final package code is in `b2f8b72`. The controller digest and plan revisions are in each service receipt. The language-only, NPU and Omni panels were outside this CUDA encoder experiment.

## Recheck after the startup profile fix

A rebuilt controller repeated the four-model crossover after the engine-managed Python identity probe began identifying its binding code for packages with an internal forward. All 24 speech chunks met the deadline. All four starts confirmed the fixed grants and reference outputs. Against 92 earlier matching starts, the second round-trip start reached 365.87 active generation tok/s versus the prior 365.51. It missed all four latency records. Embedding P95 was 12.06 and 13.95 ms with device output, and 14.06 and 12.25 ms with both copies captured. Neither provider consistently led across starts. [Four raw runs](profile-update-runs.json.gz) · [Matched records and per-start results](profile-update-summary.json)
