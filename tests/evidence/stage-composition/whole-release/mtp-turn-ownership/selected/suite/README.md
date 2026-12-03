# Complete replay of the selected MTP and tree profiles

Six independently started services used the same binary and fixed device grants as the [preceding complete suite](../../suite/README.md). The 0.8B short release kept round ownership and the long release selected turn ownership. Their manifests and adapter hashes are in the [selected release qualification](../README.md). The 4B and 8B panels retained their prior content revisions. All six runs used worker CPUs 0–7, cooperative yield hints, batch one and four warmups. Every [request policy](request-policies.json) was checked against its panel receipt and the full token sequence. The separate short EOS workload has a different output budget in practice and is compared independently.

All 388 requests reproduced the frozen output. Across twelve throughput metrics, 12 reached the original reference, 2 reached the best preceding complete-suite measurement, and 0 reached the best matched measurement including individual trials. The deltas below include both arms of the MTP turn-ownership crossovers. Throughput comes from one timed service start per panel.

| Panel | Exact requests | Decode tok/s | End-to-end tok/s | Decode delta | End-to-end delta |
|---|---:|---:|---:|---:|---:|
| 08b-long | 128 | 342.261 | 328.457 | -0.357 | -0.442 |
| 08b-short | 48 | 352.460 | 318.209 | -0.680 | -0.928 |
| 4b-long | 64 | 117.881 | 113.276 | -0.104 | -0.115 |
| 4b-short | 42 | 242.738 | 213.388 | -0.166 | -0.124 |
| 8b-long | 64 | 106.981 | 95.047 | -0.031 | -0.028 |
| 8b-short | 42 | 211.580 | 183.615 | -0.064 | -0.048 |

[Previous suites](suites.json) · [All matched highs](all-matched.json)
