# Capture the DSpark draft head and learned tree selector in the package

The frozen Qwen3-8B FP8 target and draft ran through the public service on the same RTX 5060 Ti. The candidate lets its selector project draft features and rank the main and sibling tokens for the entire proposal width inside a single worker-local CUDA graph. The graph owns fixed inputs and outputs. Target verification, cache commit, the sampling policy, cooperative turns and the 15,360 MiB device grant were identical. The selector's Markov cache remains attached to its draft weights.

Each panel starts four independent workers in candidate, control, control, candidate order on CPUs 0–7. Each start performs four warmups, then compares every timed input and output ID with the frozen reference. The summary reports the arithmetic mean of the two service-start rates per arm. The three proposal/verification counters agree for every paired request.

| Frozen 64-token panel | Control | Captured |
|---|---:|---:|
| Decode tokens/s | 211.404 | 211.602 |
| End-to-end output tokens/s | 183.515 | 183.621 |

The short panel has 42 requests per start (168 timed responses) at proposal width 11. Both candidate decode rates exceeded both control rates. The difference is small and concerns this specific workload. [Short traces, worker receipts and source fingerprints](short/summary.json)

The original selector is AxonMill's `axonmill/runtime/dspark_markov.py` at `c73ba0d`. The package copies the [graph provider](../../../../benchmarks/dspark/projected_tree.py). The panel directory contains the narrow patches for the package declaration, target and Markov selector. The [decoder patch](dspark.py.patch) reconstructs the measured adapter from the control package. Its hook also works with the current decoder. An initial capture that allocated the published outputs inside the graph failed worker startup under the fixed allocator. Only the version that allocates these buffers before capture produced the recorded traces.
