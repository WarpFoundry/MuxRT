# NVFP4 prefill rounding on RTX 5060 Ti

We compared both 2,560-channel RMSNorm sites in all 36 Qwen3-4B
layers, using the deployed worker's live residuals. The audit covers
16 warehouse prompts of 796 tokens and 12 other prompts of 17–960
tokens from the length panel. Each single request generates one token.
All 28 first tokens matched the [previous worker](../../long-grid/README.md).

The temporary worker repeats normalization from the committed residual
and checks every BF16 result against the live result. It also computes
a reference with FP64 accumulation, square root and scaling on the same
residual, rounded once to BF16. All three paths use the same NVFP4
packer and the checkpoint's scale. The reference therefore isolates
normalization rounding and cannot validate the packer itself.
No reference result enters live inference. Temporary GPU allocations,
synchronization and file writes are confined to this audit. Its timings
are excluded from the performance comparison.

The alternative uses FP32 fused multiply-adds to track rounding in the
mean, reciprocal square root and weighted product. It uses the remaining
signed error to resolve BF16 ties. The original reduction of the squares
is unchanged. Counts below are unequal BF16 elements, E2M1 codes and
active E4M3 block scales relative to the reference. A block has 16
elements. One changed scale can affect multiple codes.

| Panel and site | Rows | Original BF16 / code / scale | Alternative BF16 / code / scale |
|---|---:|---:|---:|
| Warehouse input | 458496 | 17831 / 133 / 1 | 5032 / 346 / 17 |
| Warehouse post-attention | 445776 | 11110 / 325 / 49 | 4448 / 185 / 1 |
| Length input | 235512 | 6010 / 139 / 26 | 2720 / 197 / 15 |
| Length post-attention | 229123 | 5881 / 138 / 29 | 2223 / 123 / 9 |

The terminal layer processes only the last query after KV append for
prompts of at least 128 tokens. This accounts for fewer post-attention
rows. Warehouse prompts share substantial prefixes. The counts measure
these executions, including repeated rows.

## Post-attention experiment

The alternative reduced post-attention differences on both panels but
increased input code differences. We therefore tested just the
post-attention change in a separate worker without the FP64 probe.
This applies to both prefill and decode. Model files, compute precision,
KV configuration and sampling match the [full-cache replay](../full-cache/README.md).
The panels informed the choice of site and are unsuitable as a held-out
accuracy estimate.

The candidate scored 24/32 short and 10/32 lookup, compared with the
deployed worker's 24/32 and 4/32. Each warehouse question occurs twice.
The candidate retained all items passed by default vLLM. It missed
add/6 and lookup 25 and 35 relative to the fresh 128 control, and
lookup 25 against both 320 controls. The [strict comparison](../nvfp4-reductions/README.md)
still fails. The experimental build stays outside the shipped plugin.

Four independent warm services each ran five staggered pairs. Both token
streams matched default vLLM throughout. Each row gives within-process
medians. The trial had slightly lower ongoing throughput on both starts.

| Order | Incoming TTFT ms | Input tok/s | Ongoing tok/s | Pair total ms |
|---|---:|---:|---:|---:|
| Base 1 | 50.61 | 18968.58 | 117.80 | 407.96 |
| Trial 1 | 50.95 | 18841.26 | 117.39 | 409.47 |
| Trial 2 | 50.63 | 18959.59 | 117.61 | 408.56 |
| Base 2 | 50.28 | 19093.84 | 117.83 | 407.79 |

## Reproduction

Use the CUDA 13 toolchain and cuBLASLt SDK from the parent replay,
the NVFP4 model directory and the native CLI with the a152e83a worker.
The first two commands compile isolated plugins. Only the final checker
uses the committed receipts directly and needs no GPU. Append
`--require-parity` to reproduce the failing item gate.

```bash
T=replays/benchmarks/native_stock
work=$(mktemp -d)
python3 "$T/rms_oracle.py" "$FP" "$BIN" "$work/oracle.json"
python3 "$T/rms_oracle.py" "$FP" "$BIN" "$work/trial" --post-only
for arm in base1 trial1 trial2 base2 quality; do
  exe="$work/trial/bin/muxrt"
  flags=()
  case "$arm" in
    base*) exe="$BIN" ;;
    quality) flags+=(--quality) ;;
  esac
  python3 "$T/prefill_slice.py" "$FP" "$exe" "$work/$arm.json" --staggered --mixed --slice-ms 0 "${flags[@]}"
done
python3 "$T/check_rms_oracle.py" "$FP"
```
