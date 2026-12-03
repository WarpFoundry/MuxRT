# Reuse the tied vocabulary for embedding lookup

The optional external model package at 4433352 gathers embedding rows from its resident tied output projection. A warm chat previously copied 209,920 bytes of host embedding rows. The same request now transfers 328 bytes of token indices. The total fixed memory grant, weights, precision, operator library and prompt are identical. Uncached tables keep their previous lookup path.

| Resident package | Host row lookup (ms) | Device lookup (ms) | Full-panel prefill, archived / device lookup (s) |
| --- | ---: | ---: | ---: |
| BF16 base | 329.09 | 325.03 | 124.80 / 123.30 |
| Full-width packed BF16 | 334.24 | 331.41 | 122.08 / 115.51 |
| Pruned INT8 | 318.92 | 316.09 | 120.65 / 113.65 |

Each service comparison used a device/host/host/device order with two independent starts and three measured warm requests per arm. Two further untimed requests supplied transfer counters. Each public result matched the archived generated IDs and decoded text. All three 120-row fidelity runs reproduced their reference streams byte for byte. The final BF16 base also completed the 22-row gate in 9.413 seconds of prefill versus the archived 9.454 seconds.

The model checks public token indices on the host before GPU indexing. A service received two out-of-range IDs, returned a request-local error each time and executed the subsequent valid request under the same request ID and worker PID. The installed full-width release retained its content identity after moving to the local model collection and was started and unloaded twice. Use the resident-service reproduction commands with model source revision 4433352. [Measurements](summary.json) · [Full reports, transfer deltas, invalid inputs and installed-release checks](receipts.json.gz)
