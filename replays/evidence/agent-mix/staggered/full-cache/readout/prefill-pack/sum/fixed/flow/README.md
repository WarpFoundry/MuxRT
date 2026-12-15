# Two paths from NVFP4 down projections to the first token

We replayed the [128-row experiment](../README.md) on Qwen3-4B-NVFP4
on a single RTX 5060 Ti. For each of 128 requests we ran 37 independent
prefills. Limit L selects tiled reductions for blocks 0 through L-1
and production reductions for the rest. Both endpoints reproduced
the first tokens in the corresponding archived mixed-arrival runs.
The original inventory prompts occur twice. Timings are excluded.

At limit 36 the observer repeats each down projection on the exact
same packed activation with the production algorithm. It checks the
two BF16 outputs, adds each to a copy of the incoming residual, and
compares the next QKV codes and scales. The following post-attention
addition consumes a BF16 rounding of the residual. Its preceding
QKV RMSNorm consumes the unrounded sum. The last layer has no next
QKV input. Positions, KV pages and prefill attention are unchanged.

| Panel | Different BF16 outputs | Different rounded sums | Different QKV codes | Different scale bytes | First-token transitions |
|---|---:|---:|---:|---:|---:|
| Original | 40,779 | 14,774 | 506 | 3 | 60 |
| Independent | 35,148 | 12,671 | 547 | 78 | 55 |

A transition means the first token changes between limits L and L+1.
This measures the effect of switching block L conditional on preceding
tiled blocks. A request can change multiple times or return to its
starting token. Of 115 transitions, blocks 0 through 4 contributed
4, 38, 23, 30 and 18. The other two occurred at block 33.
Only 37 requests differed between endpoints. These are observations
on this checkpoint and GPU, not a general layer selection rule.

## Isolating the paths

At each transition we also ran two hybrid prefills. Both retained the
same prefix and later production projections. One used the tiled sum
only for the next QKV quantization and the other only for the residual
connection. A second run reproduced all 230 hybrid outputs.

| Which isolated substitution reproduced the new first token? | Transitions |
|---|---:|
| Only the residual | 44 |
| Only QKV packing | 13 |
| Either alone | 22 |
| Neither alone | 36 |

A change in downstream codes cannot always be attributed to the first
quantizer. In 37 transitions the immediate QKV codes and scales were
identical and the residual alone reproduced the change. Conversely,
three transitions had identical rounded residuals and a changed QKV
input. The verifier checks both isolated outcomes in these cases.

For each request we collected first tokens from successful answers of
production and the six archived vLLM controls. At every common limit
at least nine request instances with a nonempty set fell outside it.
On add/6 and independent lookup/27 the first token never changed.
Matching a first token alone would not prove correctness. A different
first token may also lead to a valid answer. This experiment leaves the
full-response accuracy gate and production policy unchanged.

## Reproduction

Use the [parent environment](../README.md). The probes require
single-request CUDA execution and temporary allocations. Each sweep
record contains 37 first token IDs and 36 layer records. Layer fields
are block index, rows, unequal down outputs, unequal rounded sums,
unequal QKV codes, unequal scale bytes and earliest changed packed
channel (group start for scales, row count times 2560 if unchanged).
Hybrid fields are request index, block index, QKV-only token and
residual-only token. Indices start at zero.

```sh
T=replays/benchmarks/native_stock
work=$(mktemp -d)
python3 "$T/down_reduction.py" "$BIN" "$work/observer" --tile-rows --observe
python3 "$T/down_flow.py" "$work/observer/bin/muxrt" "$FP" "$work/run.json"
python3 "$T/down_reduction.py" "$BIN" "$work/routes" --tile-rows --isolate
python3 "$T/down_routes.py" "$work/routes/bin/muxrt" "$FP" "$work/run.json" "$work/routes.json"
python3 "$T/check_down_flow.py" "$FP"
```

The last command audits the committed gzip receipts, including the
worker identities, checkpoint, GPU, input schedules and endpoint tokens.
