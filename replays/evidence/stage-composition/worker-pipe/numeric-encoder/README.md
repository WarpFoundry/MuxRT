# Optional worker result encoding

The package manifest selects an installed callable, the resolved plan pins the
selection and one worker activation confirms it. The service and offline SDK
use the same receipt check. Both arms used the same release-built controller,
interpreter, BGE implementation, weights, tokenizer, stage bindings and fixed
grant. Only the BGE target declared the numeric encoder in the candidate. The
native encoder dependency was pydantic-core 2.50.4.

## Dense output on CUDA

Control and candidate ran in A–B–B–A order, two fresh starts per arm. Each
start ran four warm-up cycles followed by 48 measured requests at each of nine
shapes. Each shape has 96 warm observations per arm. The table shows client
latency for a completed service request in milliseconds. The offline SDK also
replayed all nine shapes at every start. All service and SDK output hashes
match. [Raw measurements](embedding.json.gz) · [Installed deployment](installed.json)

| Input | Standard median | Numeric median | Standard P95 | Numeric P95 |
| --- | ---: | ---: | ---: | ---: |
| Three reference texts | 2.566 | 2.404 | 3.053 | 2.914 |
| One short sentence | 2.040 | 2.044 | 2.449 | 2.554 |
| Three texts in reverse order | 2.502 | 2.315 | 2.967 | 2.781 |
| One repeated phrase | 2.290 | 2.232 | 2.804 | 2.684 |
| 4 × 126 characters | 4.191 | 3.925 | 4.739 | 4.424 |
| 8 × 510 characters | 15.484 | 14.866 | 16.302 | 15.627 |
| 4 × 510 characters | 8.668 | 8.358 | 9.189 | 8.944 |
| 8 × 254 characters | 11.034 | 10.488 | 11.523 | 10.917 |
| 8 × 253 characters | 10.292 | 9.691 | 10.815 | 10.094 |

## Shared GPU

Generation, ASR, embedding and decision requests arrived on the same frozen
schedule under the same fixed grants. Each cell pools twelve requests over two
starts per arm. At this sample count nearest-rank P95 equals the maximum.
Tail measurements describe this workload and both starts. [Raw replays](mixed.json.gz) · [Historical comparison](mixed-history.json)

| Metric | Standard | Numeric for BGE |
| --- | ---: | ---: |
| Asr arrival to completion P95 (ms) | 35.86 | 33.92 |
| Generation arrival to completion P95 (ms) | 371.96 | 369.24 |
| Embedding arrival to completion P95 (ms) | 13.77 | 14.88 |
| Decision arrival to completion P95 (ms) | 9.95 | 10.80 |
| Generation (tokens per active second) | 363.22 | 363.24 |
| Audio deadline misses | 0.00 | 0.00 |

The candidate's slowest embedding request waited 8.17 ms for its first dispatch.
Of that wait, 6.74 ms overlapped the generation worker's prefill turn. Its embedding dispatch
occupied 2.35 ms. The control tail occurred at a different arrival and waited
4.60 ms. These samples distinguish instance execution cost from shared-device
queueing. [Per-request timing](mixed-summary.json)

## CPU encoding cost

The CPU fixture replays actual output frames for the four roles, with the same
interpreter and CPU affinity in both arms. Each role ran 240 times per start,
with two starts per arm. Times below are median microseconds spent encoding one
reply. The raw file also contains public service latency. [Raw frames benchmark](cpu.json.gz)

| Output | Standard | Numeric |
| --- | ---: | ---: |
| Decision | 1.16 | 1.72 |
| Speech | 1.38 | 1.77 |
| Generation | 4.93 | 10.52 |
| Embedding | 399.60 | 99.23 |

## Other workloads and acceptance

The six language panels replayed 388 frozen requests with exact tokens. They
reached 1 of 12 historical rate records. The first
candidate mixed start reached 0 of five historical records over
224 matching prior starts. [Language rates](language-report.json) · [Mixed rates](mixed-history.json)

HTTP and offline SDK independently round-tripped 1,024 finite binary64 values
with zero bit mismatches. A CUDA diffusion request that overflowed failed on
its own while a streaming peer resumed and healthy batch members completed.
The NPU replay reproduced the prior output; a 45 MiB admission shortfall kept
the active instance serving. A delayed reply from a retired CUDA worker left
its replacement's grant intact. The Omni Thinker replay matched greedy reference
tokens on image, audio and paired input, including interleaved sessions.
[Float bits](float-bits.json) · [Invalid output](invalid-output.json) ·
[NPU admission](npu-denial.json) · [Replacement](replacement.json) · [Omni](omni.json.gz)

To reproduce the transport comparison, run the same worker interpreter with
`python -m replays.benchmarks.scheduler_ticks.worker_frames src/runtime target/release/muxrt result.json`,
then repeat with `--result-encoder plugins.transport.numeric_json:encode`.
For CUDA use `replays.benchmarks.stage_composition.embedding_latency` on two
manifests differing only in the selected encoder. Pass `--extended-shapes
--repeats 48 --sdk target/release/examples/stream_input`.
