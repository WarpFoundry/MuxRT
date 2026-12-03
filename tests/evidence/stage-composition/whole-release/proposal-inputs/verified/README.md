# Six generation panels with recorded worker identities

All six batch-one panels ran on one RTX 5060 Ti, used four untimed warmups per start, and shared the same controller executable, cooperative yield setting and worker CPUs 0–7. The 4B panels used the projected XPress package with isolated draft inputs. Each file has an adjacent `-receipt.json` that links its SHA-256 to the content revision, device, grant, loaded bindings, worker PID and controller. This second full suite used the b73878d controller, including the persistent fixed-profile cache migration, and six new service starts. Each resolved revision, stage binding and fixed reservation matched the [preceding suite](../suite/README.md). The 4B qualification runs now count as independent history.

All 388 input/output sequences matched. Of twelve throughput rates, 12 reached the original frozen rates, 4 reached the highest matched rates from before this experiment, 5 reached the highest preceding complete-suite rates, and 2 reached the highest matched rates including individual trials from this experiment. Deltas below use the last comparison, including the throughput of the discarded borrowed-input prototype on its frozen workloads.

| Panel | Requests | Decode tok/s | Request tok/s | Decode delta | Request delta |
|---|---:|---:|---:|---:|---:|
| 08b-long | 128 | 342.618 | 328.899 | +0.172 | +0.221 |
| 4b-long | 64 | 117.984 | 113.381 | -0.001 | -0.010 |
| 8b-long | 64 | 106.981 | 94.933 | -0.011 | -0.136 |
| 08b-short | 48 | 352.740 | 318.671 | -0.400 | -0.467 |
| 4b-short | 42 | 242.612 | 213.220 | -0.293 | -0.292 |
| 8b-short | 42 | 210.935 | 183.157 | -0.477 | -0.385 |

[Complete-suite comparison](suites.json) · [All matched highs](all-matched.json)
