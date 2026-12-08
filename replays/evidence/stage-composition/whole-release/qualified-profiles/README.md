# Whole-package replay with qualified turns on all three model sizes

All 388 requests exactly reproduced the frozen token IDs. One release build from bd7a3aa served six serial panels on the RTX 5060 Ti. Each started its own service with four warm-ups, batch one, CPU affinity 0–7, cooperative hints and the checkpoint's stop IDs. The order was 0.8B long, 4B long, 8B long, 0.8B short, 4B short, 8B short. Relative to the previous combined suite both 8B profiles now use up to twelve verification rounds per turn. The 0.8B and 4B long profiles retain their respective 24 and 12 round settings.

| Panel | Exact requests | Decode tok/s | Request tok/s | Decode margin vs all prior highs | Request margin vs all prior highs |
|---|---:|---:|---:|---:|---:|
| 08b-long | 128 | 341.927 | 327.966 | +0.030 | -0.183 |
| 08b-short | 48 | 348.026 | 314.768 | +0.127 | -0.096 |
| 4b-long | 64 | 117.703 | 113.114 | -0.040 | -0.041 |
| 4b-short | 42 | 241.535 | 212.492 | -0.138 | -0.088 |
| 8b-long | 64 | 106.696 | 94.827 | -0.252 | -0.197 |
| 8b-short | 42 | 211.236 | 183.365 | +0.046 | +0.048 |

Nine of twelve rates reached the best values from all preceding full suites. Four reached the stricter maxima including earlier independent package qualification starts. The largest shortfall in the latter comparison was 0.252 decode tok/s on the 8B long panel. This is a single service start per workload. [Profile fingerprints](profiles.json) · [Full-suite gate](suites.json) · [Strict gate with individual source traces](all-matched.json)

The raw gzip files contain one record per request. Reproduce the strict gate with the comparison command in the [previous suite](../combined-profiles/README.md), selecting this directory for `--runs`, adding `combined-profiles` to `--prior-runs`, and adding each `dspark-turns/*-8b-{short,long}.jsonl.gz` with `--prior-panel` for the corresponding span. The strict gate returns exit status 1.
