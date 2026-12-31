# Residual divergence under identical token histories

The first difference in all 48 steps appeared after the first routed and shared MLP. The last prompt row and each decode row matched through the first linear attention. With identical token histories, 5 of 48 next-token winners changed. This compares two **MuxRT** builds. It cannot localize the first difference between MuxRT and Flare.

We compared the uniform worker with the [MLP-only merge trial](../merge-policy/) on one RTX 5060 Ti. For each of the first three archived generation prompts (16, 128 and 512 tokens), the candidate and control both consume the control's first 15 greedy tokens. The next token is recorded before substituting the common input. The [control](control.json) reproduced the uninstrumented winners and winning scores exactly. [Candidate](shared.json) differences were at zero-based output positions 0 and 1, 4 and 9, and 3 respectively. These are synthetic timing prompts. No question or holdout labels enter capture.

## Last-row residuals

The test-only patch copies one 8,192-word BF16 residual per operation, including the lookup, in [plan order](../pinned-preload/plan.json). Each prefill prompt fits one grant. Decode steps have one row each. AxonMill compares each pair and aggregates relative L2 as the square root of total squared difference divided by total squared control magnitude. Rows below are sampled after the MLP, using zero-based layer indices.

| Layer | Prefill, 3 positions | Decode, 45 positions |
|---:|---:|---:|
| 0 | 0.00227 | 0.00352 |
| 9 | 0.06902 | 0.12246 |
| 19 | 0.16854 | 0.28836 |
| 29 | 0.21332 | 0.48315 |
| 39 | 0.24191 | 0.36076 |

[All 81 operations](drift.json) show accumulated differences. A later peak cannot identify a faulty operation. Capture excludes earlier prompt rows, KV storage and internal recurrent matrices. The synchronized copies invalidate timing. Retain the control based on the [development results](../merge-policy/report.json).

## Reproduction

Run `bash check.sh` here to check the archived coverage, positions, hashes and predicted IDs. For fresh traces run `bash capture.sh MODEL LAYOUT NEW_OUTPUT_DIRECTORY` with the pinned model and CUDA_HOME. This creates two native instrumented builds in a temporary directory, verifies source identity before and after, and keeps the request, plan and traces (about 122 MiB) in the new directory.

For offline comparison use [AxonMill 9bdb8ab](https://github.com/WarpFoundry/AxonMill/blob/9bdb8ab/docs/development.md#compare-residuals-along-a-mixed-text-plan) on those four files. Compare the resulting JSON with drift.json. The native builds have no AxonMill runtime dependency.
