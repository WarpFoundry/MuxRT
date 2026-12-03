# Combined MTP, buffered XPress and committed DSpark features

The final controller and three independently selected decoder packages ran through the public service. The frozen inputs, EOS handling, output caps, eight worker CPUs, batch size and four untimed warmups matched the preceding suite. Each panel used one service start on one RTX 5060 Ti. All 388 responses matched the archived token IDs. [Exact release identities](profiles.json)

Of the twelve rates, 12 reached the original frozen reference rates, 8 reached the best matched rates on record before this round started, and 7 reached the highest preceding complete-suite rates. Including individual trials and the latest completed suite, 1 rates reached the matched maxima. Deltas below use the last, strictest comparison.

| Panel | Requests | Decode tok/s | Request tok/s | Delta to best decode | Delta to best request |
|---|---:|---:|---:|---:|---:|
| 08b-long | 128 | 342.371 | 328.328 | -0.075 | -0.151 |
| 08b-short | 48 | 351.472 | 317.241 | -0.345 | -0.741 |
| 4b-long | 64 | 117.888 | 113.287 | -0.082 | -0.081 |
| 4b-short | 42 | 242.722 | 213.325 | -0.073 | -0.053 |
| 8b-long | 64 | 106.973 | 95.050 | -0.019 | -0.019 |
| 8b-short | 42 | 211.360 | 183.460 | -0.014 | +0.005 |

[Complete-suite highs](suites.json) · [Individual and complete-suite highs](all-matched.json) · [4B cache crossover](../README.md) · [8B tree crossover](../../accepted-tree-features/README.md)
