# Stage a verified MTP token packet for host acceptance

The experimental target graph collects its proposal and target prediction IDs in one packet and copies it asynchronously to preallocated pinned host memory during replay. The package waits on the worker's current stream before reading the packet, uses the actual remaining proposal width on a padded tail, and keeps the existing eager readback for uncaptured verification. The host still performs the same acceptance and stop checks.

Both service runs used batch one, four warmups, the preceding release's fixed grants and the same explicit stop policy per panel. All 176 outputs matched. Short decode and request rates were 352.208 and 318.666 tok/s. Long rates were 343.166 and 329.267 tok/s. The long result exceeds the preceding direct-history high on both measures. Each initial panel used one fresh process. These results describe a candidate package.

[Implementation change](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/whole-release/graph-token-readback/candidate.patch) · [Paired workload identities and rates](rates.json)

## Long generation crossover

Four fresh service starts used the order control, candidate, candidate, control. Each replayed the same 128 requests with identical input and output IDs, verification steps and proposal and acceptance counts. Pooling token counts and elapsed times across the two starts of each arm gave the following rates.

| Package | Decode tok/s | Request tok/s |
|---|---:|---:|
| Direct history with ordinary token readback | 342.959 | 329.113 |
| Direct history with captured token readback | 342.799 | 328.887 |

A separate start of the opt-in packaged implementation measured 342.483 and 328.690 tok/s. Its two interleaved sessions reproduced their 256-token references. The crossover did not confirm the screening gain. The selected long profile keeps ordinary token readback. All rates are measured through MuxRT.

[Per-start and pooled rates](long-crossover/rates.json) · [Packaged implementation tested](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/whole-release/graph-token-readback/long-crossover/packaged.patch) · [Session receipt](long-crossover/packaged-interleaved.json)
