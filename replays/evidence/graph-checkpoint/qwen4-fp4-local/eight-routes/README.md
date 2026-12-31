# Sharing a weight read across eight assignments

Keep four assignments per group. Both eight-job candidates took longer
on the rotating 128- and 512-token prompts. These are native first-step
times on one RTX 5060 Ti, with one process per build in the order shown.
They include host work and do not establish client TTFT or Flare parity.

| Build | Registers gate / down | Changing 16 / 128 / 512 ms | Repeated 16 / 128 / 512 ms | Development ms |
|---|---:|---:|---:|---:|
| 1dc7597c | 64 / 62 | 58.92 / 199.45 / 603.66 | 29.79 / 146.13 / 586.65 | 476.18 |
| lean | 114 / 94 | 59.34 / 202.56 / 609.12 | 29.80 / 151.85 / 593.91 | 478.85 |
| paired | 140 / 103 | 58.83 / 219.33 / 633.15 | 29.80 / 158.24 / 614.89 | 479.50 |

The candidates join consecutive full groups for the same expert in
224-job waves. Each warp loads the same two output channels for eight
jobs, reducing two sets of four independently. Short groups and the
original scatter slots are preserved. The paired build retains the
original loop unrolling. Lean unrolls one iteration for eight jobs.
The register counts are from ptxas for the specialized 2048 × 512
path. None spilled. These counts cannot isolate the cause of the slowdown.

All 270 requests matched the [control](../expert-retention/) on token IDs,
winning scores, cache hits, restore counts, loads and allocated expert bytes.
The paired build also matched all 1,080 full-vocabulary rows in a separate
[streaming check](../warp-projections/). The original checkpoint passed
identity checks before and after the series.

Run `bash check.sh` to verify both patched headers and the archived results.
For a fresh diagnostic, use CUDA_HOME and nlohmann/json with
`bash replay.sh MODEL LAYOUT DEVELOPMENT.json`. Add `-Xptxas=-v` to the
compiler flags to see register use.
