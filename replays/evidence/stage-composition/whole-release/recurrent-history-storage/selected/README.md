# Shipped MTP direct-history profile

AxonMill commit `abf3e88` exposes `snapshots_direct_history` in the package builder. The long MTP release selects this strategy. The preceding short release retains its original content revision. Both releases ran in MuxRT with their previous fixed grant, stop policy, weights and graph capacity. The long release reproduced both 256-token outputs across interleaved sessions and released its grant. A separate 48-request short run checked explicit EOS.

The six panels ran serially with batch one, four warmups and worker CPUs 0–7. All 388 sequences matched the frozen references. Of twelve throughput metrics, 12 reached the original baseline, 2 reached the preceding complete-suite high and 0 reached the high including compatible individual trials. The per-metric deltas below use the latter criterion, including both arms of the truncated-draft and direct-history crossovers.

| Panel | Exact | Decode tok/s | Request tok/s | Decode delta | Request delta |
|---|---:|---:|---:|---:|---:|
| 08b-long | 128 | 342.739 | 328.944 | -0.155 | -0.115 |
| 08b-short | 48 | 352.265 | 318.475 | -0.875 | -0.663 |
| 4b-long | 64 | 117.893 | 113.296 | -0.092 | -0.096 |
| 4b-short | 42 | 242.724 | 213.304 | -0.181 | -0.208 |
| 8b-long | 64 | 106.947 | 95.020 | -0.065 | -0.055 |
| 8b-short | 42 | 211.528 | 183.578 | -0.116 | -0.085 |

[Long manifest](long-manifest.json) · [Interleaved sessions](interleaved.json) · [EOS receipt](explicit-eos-receipt.json) · [Comparison inputs](suite/comparison-inputs.json) · [Full results](suite/all-matched.json)
