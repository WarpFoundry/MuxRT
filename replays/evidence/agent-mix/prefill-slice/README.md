# Pausing prompt processing during active decode

A resident Qwen3-4B service receives a 32-token prompt generating 48
tokens. The client waits 110 ms and submits a 960-token prompt generating
eight tokens. The two inputs come from the mixed-length panel. Each run
warms the model, then repeats the staggered arrival five times. Both
precisions use matching local checkpoints across the three native builds
on one RTX 5060 Ti 16 GB. All runs set `step_slice_ms` to 16.

The baseline is rc42. Its worker accepted the grant but only paused on
an external hint. The second worker (533fe3ca) observes the grant at
layer boundaries and copies suspended activations to host memory. The
final build (b89d6671) retains them in existing CUDA scratch. No run
enables the separate yield hint. All outputs matched the baseline
within precision.

## Median service timings

The gap is the longest interval between consecutive generated tokens
in the first request, measured from service trace completion timestamps
and then summarized across the five trials. The CLI returns complete
answers, so these are internal timings. Incoming work sums the dispatch
intervals through the first generated token, excluding time spent waiting
for the other session. All times are milliseconds.

| Precision and build | Max gap | First request total | Incoming first token | Incoming work | Pauses |
|---|---:|---:|---:|---:|---:|
| BF16 rc42 | 170.58 | 1048.90 | 156.07 | 151.44 | 0 |
| BF16 host copy | 38.24 | 1097.46 | 407.95 | 197.70 | 11 |
| BF16 device copy | 32.31 | 1056.01 | 366.54 | 157.23 | 11 |
| NVFP4 rc42 | 48.33 | 422.29 | 41.35 | 39.97 | 0 |
| NVFP4 host copy | 28.83 | 437.18 | 72.73 | 54.27 | 2 |
| NVFP4 device copy | 24.05 | 423.64 | 58.37 | 41.24 | 2 |

The first request advanced by a median of 11 BF16 or two NVFP4 tokens
during the incoming prefill. Shorter interruptions increased the wait
for the incoming request. The grant is cooperative and cannot cap an
individual layer or guarantee a token interval. The deployment default
remains unchanged. These measurements compare native scheduling options
and do not establish a speedup over another engine.

## Reproduction

Use one CLI path and matching plugin directory per build. The first
command uses the installed Python tokenizers and numpy packages to
reconstruct the panel. Repeat with each model directory and build on
an idle GPU. The final command checks all six committed runs on CPU.

```bash
T=replays/benchmarks/native_stock
python3 "$T/prefill_slice.py" "$MODEL" "$BIN" run.json
python3 -m tests.plugins.native_grouped "$FINAL_BIN" "$MODEL"
python3 "$T/check_prefill_slice.py"
```

The grouped regression separately tests a simultaneous pair under
a 2 ms grant, expired grants, cancellation, slot reuse, reverse-order
resumption and unbudgeted controls. The simultaneous pair uses the
initial batch budget fix from 4660ac42.
