# Six generation panels with recorded worker identities

All six batch-one panels ran on one RTX 5060 Ti, used four untimed warmups per start, and shared the same controller executable, cooperative yield setting and worker CPUs 0–7. The 4B panels used the projected XPress package with isolated draft inputs. Each file has an adjacent `-receipt.json` that links its SHA-256 to the content revision, device, grant, loaded bindings, worker PID and controller. The measurements used independent service starts serialized with other qualification runs on this card. The two 4B candidate traces also appear in the [paired correctness and throughput comparison](../safe/README.md) and are excluded from their own history here.

All 388 input/output sequences matched. Of twelve throughput rates, 12 reached the original frozen rates, 5 reached the highest matched rates from before this experiment, 6 reached the highest preceding complete-suite rates, and 5 reached the highest matched rates including individual trials from this experiment. Deltas below use the last comparison, including the throughput of the discarded borrowed-input prototype on its frozen workloads.

| Panel | Requests | Decode tok/s | Request tok/s | Decode delta | Request delta |
|---|---:|---:|---:|---:|---:|
| 08b-long | 128 | 342.444 | 328.678 | -0.002 | +0.141 |
| 4b-long | 64 | 117.948 | 113.346 | -0.037 | -0.046 |
| 8b-long | 64 | 106.952 | 95.025 | -0.040 | -0.044 |
| 08b-short | 48 | 353.140 | 319.138 | +0.273 | +0.434 |
| 4b-short | 42 | 242.516 | 213.076 | -0.389 | -0.436 |
| 8b-short | 42 | 211.411 | 183.543 | +0.027 | +0.083 |

[Complete-suite comparison](suites.json) · [All matched highs](all-matched.json)
