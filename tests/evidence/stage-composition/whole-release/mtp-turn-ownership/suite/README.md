# MTP turn ownership in the complete generation replay

Six fresh starts reran the exact batch-one panels from the [preceding release suite](../../projected-tree/suite/README.md) with four warmups, cooperative yield hints and worker CPUs 0–7. Both 0.8B releases used AxonMill's turn-owned verifier outputs and honored explicit stop IDs. All four other releases retained their prior revisions. The controller and device grants matched the preceding suite in all six cases. The 0.8B short full-length workload requests 64 tokens without an explicit stop. The [separate EOS workload](../README.md) requests stopping at 248046 and has different output lengths.

The [request policies](request-policies.json) were reconstructed from the launch arguments and validated against every returned token. The newer panel process also recorded them in its own receipt when available. Separate checks matched every compressed trace to its receipt hash, and both selected MTP revisions to the qualification crossovers.

All 388 requests reproduced the frozen output. Across twelve throughput metrics, 12 reached the original reference, 2 reached the best preceding complete-suite measurement, and 0 reached the best matched measurement including individual trials. The deltas below include both arms of the MTP turn-ownership crossovers. Throughput comes from one timed service start per panel.

| Panel | Exact requests | Decode tok/s | End-to-end tok/s | Decode delta | End-to-end delta |
|---|---:|---:|---:|---:|---:|
| 08b-long | 128 | 342.214 | 328.222 | -0.404 | -0.676 |
| 08b-short | 48 | 352.944 | 318.792 | -0.196 | -0.346 |
| 4b-long | 64 | 117.919 | 113.315 | -0.066 | -0.077 |
| 4b-short | 42 | 242.703 | 213.334 | -0.201 | -0.178 |
| 8b-long | 64 | 106.953 | 95.021 | -0.060 | -0.054 |
| 8b-short | 42 | 211.591 | 183.598 | -0.053 | -0.065 |

[Previous suites](suites.json) · [All matched highs](all-matched.json)
