# Whole-release service replay with resident tree-column compaction

Both 8B packages enabled the shipped column bank for this suite. The first service start of each shipped 8B package was designated for qualification. The other four panels ran fresh processes with the preceding suite's exact releases. All used the same controller, worker CPUs 0–7, four warmups, fixed grants, batch one and matched request policies on the same device. Per-panel receipts identify the service revision and trace digest.

All 388 output sequences matched. Of twelve throughput metrics, 12 reached the original reference, 4 reached the previous complete-suite high, and 1 reached the high including separate matched trials. The deltas below include the prototype column-bank measurements and qualified target-only trials listed in the comparison inputs. Each row counts one independently started service.

| Panel | Requests | Decode tok/s | Request tok/s | Decode delta | Request delta |
|---|---:|---:|---:|---:|---:|
| 08b-long | 128 | 342.735 | 328.777 | -0.431 | -0.489 |
| 08b-short | 48 | 352.903 | 318.987 | -0.237 | -0.151 |
| 4b-long | 64 | 117.961 | 113.353 | -0.024 | -0.038 |
| 4b-short | 42 | 242.655 | 213.295 | -0.250 | -0.217 |
| 8b-long | 64 | 107.210 | 95.234 | -0.000001067 | +0.001 |
| 8b-short | 42 | 212.297 | 184.143 | -0.130 | -0.107 |

[All matched highs](all-matched.json) · [Previous complete suites](suites.json) · [Comparison inputs](comparison-inputs.json)
