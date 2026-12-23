# Budgeted BF16 projection views

The worker at `4bfcdaf8` passed all 12 sequential latency comparisons on
Qwen3.5-2B and 10 of 12 on 4B. Both retained every native token and score
from the previous run. Neither met the required peer answer retention.

## Scope

MuxRT 0.2.0 host, default multi-architecture CUDA worker, CUDA 13.0.88,
RTX 5060 Ti 16 GiB, driver 595.112.07. Both plugin directories used
the same [worker binary](binaries.sha256). The worker uses the
[resident view policy](../../../../../extensions/hybrid-cuda/README.md#optional-resident-views)
and avoids two intermediate passes in wide prefill and grouped rolling
windows. These numbers measure the changes together.

Use the [sequential runner](../../../../../docs/benchmarks.md#check-both-sequential-runs)
and the original [2B and 4B weights and Hyperflare settings](../direct-2b-4b/method.md).
The native runs used direct imports, context 1024, single concurrency and
greedy generation. No speculative decoding, pruning or prefix reuse.
Only MuxRT was rerun. The comparison uses archived Hyperflare 0.7.8 results.
It does not renew paired export qualification or establish a win on unseen data.

## Latency

Each cell spans two round medians in milliseconds. Each round discards
six warmups and includes eight samples per length. First measures time to
the first token. Decode covers the remaining 15 steps. The previous worker
is the [streaming baseline](../streaming-rows/).

| Model | Input | Previous first | Previous decode | New first | New decode | Peer first | Peer decode |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-2B | 16 | 10.75–10.8 | 140.52–140.58 | 10.25–10.73 | 112.55–112.63 | 20.34–20.66 | 143.19–143.29 |
| Qwen3.5-2B | 128 | 12.46–12.5 | 140.83–140.83 | 12.02–12.4 | 112.75–112.89 | 20.63–21.03 | 143.24–143.32 |
| Qwen3.5-2B | 512 | 36.67–36.82 | 141.79–141.87 | 36.34–36.8 | 113.55–113.68 | 36.96–37.04 | 143.43–143.43 |
| Qwen3.5-4B | 16 | 24.28–24.55 | 338.45–338.56 | 23.53–23.74 | 272.85–274.2 | 44.76–44.94 | 312.23–312.23 |
| Qwen3.5-4B | 128 | 31.12–31.16 | 338.92–338.92 | 30.19–30.25 | 273.15–273.43 | 45.48–45.72 | 312.38–312.45 |
| Qwen3.5-4B | 512 | 88.26–88.3 | 341–341.07 | 85.41–85.6 | 275.12–277.06 | 85.12–85.17 | 312.88–312.9 |

The 4B first response at 512 input tokens exceeded the saved reference
by 0.24 and 0.49 ms. Both count as failures. The differences are too small
to infer a stable ordering from separate runs.

## Memory and correctness

| Model | Maximum additional resident charge | Sampled worker maximum |
|---|---:|---:|
| 0.8B | 1087 MiB | Not sampled |
| 2B | 2719 MiB | 6514 MiB |
| 4B | 6072 MiB | 14388 MiB |

The memory column uses the maximum observed CUDA process reading from
one-second polling during the run. It can miss transient peaks. The
maximum additional charge is the worker's full offer above its uncached
base. On 0.8B the [budget test](budgets.txt) compared the base, first and
full choices under explicit device limits. The three runs returned the
same 48 IDs. The two-session, chunking and prefix recomputation checks
also passed on 0.8B. See [device cases](tiles.txt) and [tier checks](views.txt).

The same 384 questions and 960 timing positions per model retained native
answers, generated tokens and scores. The 0.8B direct import scored 109 and
matched both earlier export captures. 2B scored 131 and lost two required
peer answers. 4B scored 185 and lost four. See the [AxonMill screen](screen.json).

Run `bash recheck.sh` to verify this record. It expects a negative peer
verdict. Use `bash ../../../../benchmarks/decoder_panel/check-sequential.sh .`
to obtain the full matrix and failure exit code.

## Same-device isolation

Use the [lifecycle probe](../../../../benchmarks/decoder_panel/README.md#shared-service-lifetime)
at 51f534d5 or later with the host and worker identified above.

```sh
bash replays/benchmarks/decoder_panel/lifecycle.sh "$HOST" \
  "$HOME/models/Qwen3.5-2B" "$HOME/models/Qwen3.5-4B" 300 --isolated
```

Both routes use the same 16 input IDs. Each standalone import produced a
distinct continuation. The shared service loaded both models on one
RTX 5060 Ti with two slots per model. The probe compared the initial
generation, the sibling response and the retry after each cancellation
against the corresponding standalone IDs. It also disconnected each
consumer after one committed token, checked that the other route completed
and verified that only the original resident owners remained.

The [300-cycle run](isolated.json) alternated cancellation between routes.
Memory values are process readings at approximately half-second intervals,
ordered by process ID. They exclude the desktop and may miss transient
allocations. Elapsed times cover the cancellation loop only. This check
does not measure the Hyperflare baseline or resume a cancelled session.
