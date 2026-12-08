# Exploratory draft cache crossover

The dynamic Qwen3-4B XPress release and a draft adapter with preallocated full-attention KV ran in candidate/control/control/candidate order on one RTX 5060 Ti. Every timed request ran through the same 792b4d0 service, at batch one, using four warmups, worker CPUs 0 through 7, cooperative cancellation and 12 verifier rounds per scheduling step. The package revisions share weights and operators. Both arms reserved 12,928 MiB on the GPU and 2,048 MiB of host memory.

| Panel | Requests per arm | Dynamic decode tok/s | Buffered decode tok/s | Dynamic request tok/s | Buffered request tok/s | Replacement P95 dynamic / buffered |
|---|---:|---:|---:|---:|---:|---:|
| Short, up to 64 tokens | 84 | 241.87 | 242.70 | 212.55 | 213.28 | 92.79 / 92.47 ms |
| Long, up to 256 tokens | 128 | 117.71 | 117.89 | 113.13 | 113.29 | 102.74 / 104.29 ms |

All 424 responses matched frozen token IDs. Each cancellation comparison measured 16 replacement requests per arm. The candidate used a new cache bank per session and rolled each layer's valid length back to the committed prefix. Its throughput gains were small, and the long-panel replacement P95 rose by 1.55 ms. This experiment preceded the final context admission check and maximum-allocation startup probe.

To reconstruct the exploratory candidate, apply the archived zero-context patch to a copy of the f40c767 adapter with `git apply --unidiff-zero`, and use the appropriate candidate manifest in this directory. The control used the earlier 03639b93 adapter and the dynamic cache. Reproduce the summaries with `replays.benchmarks.stage_composition.turn_comparison`, using the matching 4B short or long frozen service trace, cancellation archive, and the two traces per arm. [Long comparison](long-summary.json) · [Short comparison](short-summary.json)
