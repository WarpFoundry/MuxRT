# Short tree graph in the complete generation replay

Six fresh service starts used the same binary, device, worker CPUs 0–7, cooperative yield setting, input panels, stop tokens and batch-one protocol as the [preceding full replay](../../proposal-inputs/verified/README.md). The 8B short panel used the graph-qualified revision. The other five selections kept their previous revisions. The controller hash, fixed grants and stage receipts were checked on every start. Each trace has a paired receipt.

All 388 requests reproduced the frozen output. Across twelve throughput metrics, 12 reached the original reference, 3 reached the best preceding complete-suite measurement, and 0 reached the best matched measurement including individual trials. The deltas below include both arms of the preceding 8B crossovers. Throughput comes from one timed service start per panel.

| Panel | Exact requests | Decode tok/s | End-to-end tok/s | Decode delta | End-to-end delta |
|---|---:|---:|---:|---:|---:|
| 08b-long | 128 | 342.472 | 328.596 | -0.146 | -0.303 |
| 08b-short | 48 | 352.766 | 318.512 | -0.374 | -0.626 |
| 4b-long | 64 | 117.910 | 113.299 | -0.075 | -0.093 |
| 4b-short | 42 | 242.830 | 213.410 | -0.074 | -0.102 |
| 8b-long | 64 | 106.951 | 94.948 | -0.062 | -0.127 |
| 8b-short | 42 | 211.475 | 183.507 | -0.169 | -0.156 |

[Previous suites](suites.json) · [All matched highs](all-matched.json)
