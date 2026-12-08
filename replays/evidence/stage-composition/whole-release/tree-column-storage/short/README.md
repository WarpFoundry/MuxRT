# Compact accepted KV columns on a dense verification tree

On a sibling hit, the original package builds key and value views on the host for each attention layer, then copies the selected column. AxonMill commit `56cd7db` can move one column across all compatible resident layers with one CUDA kernel. The device pointer table belongs to the configured graph and retains the backing tensors. The operator prepares itself on the initialized bank before inference and shares one launch specialization across token positions. MuxRT commit `ca857ab` packages and selects the operator.

The 8B short panel used 42 requests (14 prompts repeated three times), batch one, four warmups, identical stop IDs, worker CPUs 0–7, a fixed grant and the same service binary. Each row below is a fresh service start. All output IDs match the frozen reference. Request throughput includes the public service round trip.

| Variant | Decode tok/s | Request tok/s |
|---|---:|---:|
| Initial operator, first-use compilation | 211.018 | 183.182 |
| Original control | 211.529 | 183.592 |
| Original control | 211.463 | 183.472 |
| Initial operator, repeated start | 212.184 | 184.060 |
| Prewarmed position-independent kernel | 212.336 | 184.100 |
| Prewarmed position-independent kernel, repeated start | 212.426 | 184.250 |
| Shipped package option | 212.297 | 184.143 |

The first-use candidate's first repetition measured 207.425 decode tok/s and subsequent repetitions measured 212.903 and 212.820. Position-independent startup preparation removed that observed first-start penalty in the matched service panel. The shipped result exceeds the preceding qualified historical highs of 211.644 decode tok/s and 183.663 request tok/s. This comparison covers one model, tree layout, device and generation length.

[Per-start and per-repeat rates](rates.json) · [Preceding historical highs](../../recurrent-history-storage/selected/suite/all-matched.json)
