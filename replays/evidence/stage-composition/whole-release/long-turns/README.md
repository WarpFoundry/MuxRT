# Cooperative turn size for long solo generation

The service and worker used the same 0.8B Qwen3.5 target, width-three INT4 MTP draft, weights, GPU graphs and CPU set 0–7. This package-level experiment only changed the maximum verification rounds and elapsed time per cooperative turn. The independent historical qualification for the original profile remains in the [six-panel report](../grant-admission/README.md).

Four service starts ran serially in 12/24/24/12-round order. Each served all 128 frozen long-panel requests (64 prompts repeated twice) after four warm-ups. The output cap remained 256 and stop ID 248046 was enabled. Every request reproduced its exact historical token sequence and had the same total number of recorded verifier rounds in all starts. Timing spans the real Unix socket, with decode timing beginning at the first generated token. The optional slice telemetry was read after recording the client completion time.

| Package limits | Requests | Decode tok/s | Request tok/s | Slices | Verifier rounds | Slice P95, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 rounds, 96 ms | 256 | 340.96 | 327.14 | 1372 | 14712 | 95.26 |
| 24 rounds, 192 ms | 256 | 341.79 | 328.01 | 740 | 14712 | 191.57 |

The previously archived highs for the unchanged workload were 340.93 decode tok/s and 327.11 whole-request tok/s. Longer turns change the maximum uninterrupted work when no yield is requested. Each worker checked its cooperative hint between rounds. The following crossover measured foreground responses under contention.

To reproduce, start from the qualified solo release. In a separately versioned copy change only `targets.cuda.speculative_decoding.options.rounds_per_step` from 12 to 24 and `slice_ms` from 96 to 192. Keep the original deployment outside-pool allowance (1,280 MiB). Enable `MUXRT_COOPERATIVE_YIELD=1` and run the stage-composition panel on each deployment with `--mtp --tokens 256 --stop-id 248046 --worker-cpus 0 1 2 3 4 5 6 7 --record-slices`. The frozen input is [reference-08b-long.jsonl.gz](../reference-08b-long.jsonl.gz). [Pooled results and each start](summary.json)


## Same profiles on a shared GPU

A separate control/candidate/candidate/control crossover loaded the same two whole generation packages alongside Whisper, BGE and a decision model. Each simultaneous arrival requested all four roles. The service granted a 42 ms step budget; the worker combined it with its package limit. Both profiles retained the same device grants, verification counts and outputs. Each arm had 12 requests per role, so nearest-rank P95 is the largest observed response. These measurements use a whole generator and its own fixed grant; the staged four-model dispatcher comparison is a separate workload.

| Package limit | Active generation tok/s | Generation P95, ms | Speech P95, ms | Embedding P95, ms | Decision P95, ms | Decode dispatch P95, ms | Missed audio deadlines |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 rounds | 325.63 | 421.91 | 75.47 | 34.92 | 30.66 | 41.22 | 0 |
| 24 rounds | 325.51 | 423.66 | 76.81 | 34.04 | 34.09 | 41.22 | 0 |

Use the mixed benchmark with `--package-default --coincident-arrivals --step-slice-ms 42 --response-target-ms 120` for each generator package. [Per-start results](mixed.json) · [Traces, outputs and grants](mixed-trials.json.gz)
