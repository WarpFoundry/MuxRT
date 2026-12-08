# Dedicated short MTP in the six-panel generation suite

The release with worker-argument calibration identity ran the 32-round short MTP package and the five other previously qualified packages. The batch-one service runs used one start per panel, the same input order, eight worker CPUs, four warmups and cooperative yields. All 388 generated sequences matched the frozen tokens. [Controller and package fingerprints](profiles.json)

Of twelve throughput measurements, 12 equalled or exceeded the frozen reference, 4 reached their highest matched value recorded before this experiment, and 6 reached their highest value from prior complete suites. After including this round's independent short-MTP crossover, 4 reached their matched highs. Deltas below use that last comparison.

| Panel | Requests | Decode tok/s | Whole-request tok/s | Decode delta | Request delta |
|---|---:|---:|---:|---:|---:|
| 08b-long | 128 | 342.305 | 328.537 | -0.141 | +0.057 |
| 4b-long | 64 | 117.897 | 113.288 | -0.073 | -0.080 |
| 8b-long | 64 | 106.961 | 95.038 | -0.031 | -0.031 |
| 08b-short | 48 | 352.867 | 318.704 | +0.294 | +0.043 |
| 4b-short | 42 | 242.750 | 213.350 | -0.045 | -0.028 |
| 8b-short | 42 | 211.384 | 183.459 | +0.010 | -0.001 |

[Prior complete suites](suites.json) · [Individual and suite highs](all-matched.json) · [Dedicated and shared GPU crossover](../README.md)
