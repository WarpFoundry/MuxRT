# Capture the DSpark draft head and learned tree selector in the package

The frozen Qwen3-8B FP8 target and draft ran through the public service on the same RTX 5060 Ti. The candidate lets its selector project draft features and rank the main and sibling tokens for the entire proposal width inside a single worker-local CUDA graph. The graph owns fixed inputs and outputs. Target verification, cache commit, the sampling policy, cooperative turns and the 15,360 MiB device grant were identical. The selector's Markov cache remains attached to its draft weights.

Each panel starts four independent workers in candidate, control, control, candidate order on CPUs 0–7. Each start performs four warmups, then compares every timed input and output ID with the frozen reference. The summary reports the arithmetic mean of the two service-start rates per arm. The three proposal/verification counters agree for every paired request.

| Frozen 64-token panel | Control | Captured |
|---|---:|---:|
| Decode tokens/s | 211.404 | 211.602 |
| End-to-end output tokens/s | 183.515 | 183.621 |

The short panel has 42 requests per start (168 timed responses) at proposal width 11. Both candidate decode rates exceeded both control rates. The difference is small and concerns this specific workload. [Short traces, worker receipts and source fingerprints](short/summary.json)

The original selector is AxonMill's `axonmill/runtime/dspark_markov.py` at `c73ba0d`. The package copies the [graph provider](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/dspark/projected_tree.py). The panel directory contains the narrow patches for the package declaration, target and Markov selector. The [decoder patch](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/whole-release/projected-tree/dspark.py.patch) reconstructs the measured adapter from the control package. Its hook also works with the current decoder. An initial capture that allocated the published outputs inside the graph failed worker startup under the fixed allocator. Only the version that allocates these buffers before capture produced the recorded traces.

## Long-output crossover

The 256-token panel kept the established seven-position tree. All 64 requests and the per-request counters matched on each of the four starts. Mean decode throughput was 106.999 tokens/s for the control and 106.983 for the graph. Mean end-to-end throughput was 95.061 and 95.050 tokens/s respectively. The earlier matched single-panel highs were 106.992 decode and 95.069 end-to-end tokens/s. The kernel and target edits apply at different offsets in this release. Retain the eager long-output profile. [Long traces, worker receipts and source fingerprints](long/summary.json)
