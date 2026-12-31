# Cross-engine residuals at 128 tokens

The first observed difference on all seven inputs was the residual after layer 0 linear attention, before any routed expert merge. This narrows the search to the path from input embedding through the first residual injection. The trace cannot separate the individual operations inside that path. The two engines chose different first tokens on one synthetic input. These prompts do not measure task accuracy.

| Last-row boundary, zero-based layer | Unequal BF16 words / 57,344 | Relative L2 |
|---|---:|---:|
| 0 linear attention | 12,230 | 0.01315 |
| 0 MLP | 40,982 | 0.02264 |
| 1 lookup | 41,934 | 0.02251 |
| 9 MLP | 55,908 | 0.08163 |
| 19 MLP | 56,534 | 0.16901 |
| 29 MLP | 56,618 | 0.16854 |
| 39 MLP | 56,899 | 0.19652 |

[AxonMill report](report.json) compares 4,644,864 BF16 words across 81 operations, with Flare as the denominator. Both traces use the [plan](../pinned-preload/plan.json) as a common coordinate system. Flare executes its own signed graphs and memory placement. Only the last prefill row is sampled. Decode, earlier prompt rows and persistent states are outside this comparison.

## Controls

Use the seven distinct 128-ID prompts from the archived generation workload in sorted order, with one greedy output, no drafts or prefix cache and a 2,048-token context. The reference is the verified GB206 deployment on one RTX 5060 Ti. A private diagnostic build of [Flare 22853e75](https://github.com/local-inference-lab/hyperflare-inference/tree/22853e7540442a10958619f8ce3394e18d464ea2) adds read-only copies of selected outputs during graph construction. No kernel or checkpoint bytes are patched. The original runtime runs separately. Both verify signatures and stored data. All four passes (two per executable) returned identical [top-five log probabilities and winners](reference.jsonl). The two observed runs also produced identical [residual bytes](files.sha256), with seven distinct snapshots per run. [MuxRT winners and raw logits](muxrt.jsonl) come from the uniform worker. Synchronization and added copies preclude timing claims.

The [node list](nodes.txt) gives boundary index, Flare graph node number, function ID and number of downstream edges ordered after each copy. The observer uses only the pinned prefill128-no-mtp graph. For each selected node, it retains the original edges and adds a copy before the original direct consumers. The mapped file is private to a single local server run, reused only after each response. Function IDs 86, 77, 0, 85 and 221 use zero-based output arguments 4, 3, 5, 6 and 4 respectively. The last layer already selects one row. All other copies select row 127. The observer reads the residual, excluding the separate normalized output.

## Reproduction

Run `bash check.sh` here to check archived consistency. For fresh traces use the [verified core](../gb206-replay/), Flare 0.7.8, a local Flare source clone, its Rust build tools including CMake and protoc, and the same CUDA_HOME as the [native capture](../graph-drift/). The script builds only in temporary directories. Leave space for the Rust build and about 18 MiB for the output. Supply your own local publisher and trust files.

```sh
bash capture.sh MODEL LAYOUT CORE FLARE_SOURCE FLARE PUBLISHER TRUST NEW_OUTPUT_DIR
```

Run the [offline comparator](https://github.com/WarpFoundry/AxonMill/blob/98d8cfb/docs/development.md#compare-residuals-along-a-mixed-text-plan) with plan.json, request, reference.trace and control.trace, in that order. Compare the resulting JSON with report.json. The diagnostic reference is separate from the native MuxRT build.
