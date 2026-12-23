# First cooperative turn through the service and SDK

The dispatcher grants one model step when it assigns a new request. A cooperating worker can now open the request and finish that first step in a single command. Model packages keep their existing open and step methods. The instance owns the intermediate state and reports the same progress boundary. The controller still chooses the next turn. An unmodified ABI 1 worker receives two commands. An earlier controller can use the updated worker through the same two-command path.

If another ready job has a deadline that constrains the first turn, the host sends `open`, waits for the worker and recomputes the budget before `tick`. A regression holds one worker behind a gate, admits two timed requests, then checks the actual command sequence. The first timed request used two commands and the last used one. A separate crash replay timed out both kinds of first request, delivered a retired worker's late reply and verified that the replacement served the same request ID from its own channel. [Wire contract](../../../../../docs/interfaces.md#first-cooperative-turn) · [Budget regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/scheduler/step_budget.py) · [Retirement regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/runtime/delayed_worker_reply.py)

## Cost of dispatching three lightweight steps

The old and new release executables drove the same Python worker and the same three-step CPU fixture. The entire benchmark was pinned to CPUs 12–19. Each arm had four independent service starts with 20 warmups and 250 measured requests per start. The worker timestamps each step. First-step latency includes the client's socket connection and request submission. The complete request includes all three steps and the response. P95 is the nearest-rank percentile of 1,000 samples per arm. [Raw samples](cpu.json.gz) · [Aggregation and launch order](cpu-summary.json)

| Measured interval | Control median | Current median | Control P95 | Current P95 |
| --- | ---: | ---: | ---: | ---: |
| Submission to first step | 33.10 µs | 23.61 µs | 39.76 µs | 26.34 µs |
| Complete request | 83.74 µs | 75.06 µs | 100.91 µs | 87.54 µs |

## Four fixed-grant models sharing a GPU

The RTX 5060 Ti hosted generation, streaming speech recognition, embedding and decision. The 0.8B generator used the same layered prefill and recurrent verifier in both arms. The runs used identical worker code, fixed reservations, priorities, 42 ms step limit, inputs and planned arrivals. Two starts per arm supplied twelve requests per role. The order was current, control, control, current. All observed tokens, partial transcripts, decisions and embeddings agreed. Both arms met the 120 ms audio deadline for every chunk. [Raw service runs](mixed.json.gz) · [Pooled and per-start measurements](mixed-summary.json)

| Role | Control P95 from due time | Current P95 from due time |
| --- | ---: | ---: |
| Speech | 55.40 ms | 54.50 ms |
| Generation | 395.56 ms | 393.70 ms |
| Embedding | 12.58 ms | 15.06 ms |
| Decision | 11.00 ms | 13.43 ms |

Background generation produced 352.66 and 352.68 tokens per active second respectively. At twelve observations P95 is the maximum. A faster first command alone does not predict the ordering of simultaneous arrivals.

## Model and device coverage

The graph and time-table diffusion providers reproduced every direct image checksum across 152 isolated and eight overlapping requests. The time-table provider's median for the 32 extra one-step seeds over two starts was 4.62 ms, compared with 4.90 ms in the preceding graph-prediction archive. The Omni Thinker's image, audio and combined inputs returned the same tokens as the direct reference and the archived inputs, including an overlapping image/audio pair. These three inputs exercise multimodal generation of text. The physical Intel NPU ran the three-step denoiser on the native and site-defined queues. The offline SDK and service agreed on the alternate queue and returned the archived latents. [Image diffusion](images.json.gz) · [Omni](omni.json.gz) · [NPU](npu.json)

The archived pruned INT8 4B release also ran unchanged through its package-owned worker. Six generation requests and a next-token top-128 distribution reproduced the saved outputs exactly. The five warm generation calls had a median of 318.56 ms against 323.34 ms in the original reference. This replay used the existing on-disk install cache after a temporary-filesystem install ran out of space. [Pruned 4B replay](pruned.json.gz)

## Frozen language panels

All six panels used batch one, four warmups, the original inputs, output budgets and stop IDs, and worker CPU affinity 0–7. Each rate aggregates the entire panel. The controller checked the activation, grant and all 388 token sequences. Five of twelve rates reached the best archived value for their respective workload. The initial 0.8B short replay overlapped host-side builds/tests. Its rates remain in the primary table. A separate short-panel crossover uses the same release and CPU affinity on both controllers. [Suite report and historical highs](suite-report.json) · [Original traces and receipts](suite/)

| Panel | Exact requests | Decode tok/s | Delta vs high | Request tok/s | Delta vs high |
| --- | ---: | ---: | ---: | ---: | ---: |
| 08b-long | 128 | 362.34 | +0.153 | 347.53 | +0.237 |
| 08b-short | 48 | 367.19 | -1.338 | 329.47 | -3.343 |
| 4b-long | 64 | 124.24 | +0.021 | 119.14 | +0.030 |
| 4b-short | 42 | 248.98 | -0.213 | 218.46 | +0.039 |
| 8b-long | 64 | 111.90 | -0.069 | 98.92 | -0.060 |
| 8b-short | 42 | 216.29 | -0.095 | 187.31 | -0.041 |

The independent 0.8B short crossover used two starts and 96 requests per controller in control, candidate, candidate, control order. The model and all output sequences matched. Pooled decode changed from 367.68 to 367.95 tok/s and request throughput from 331.68 to 332.48 tok/s. The crossover is reported separately from the six primary panels. [Pooled rates](crossover.json) · [Crossover traces](suite/crossover/)

To reproduce the primary comparison at this commit, run the saved panels against the fixed archive. The strict comparison exits with status 1 while any required rate is below its matched historical high.

```sh
python3 -m replays.benchmarks.stage_composition.whole_release_report \
  --runs replays/evidence/stage-composition/worker-pipe/first-cooperative-turn/suite \
  --prior-archive replays/evidence --require-highs
```
