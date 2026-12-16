# BF16 restoration width and cache placement

One RTX 5060 Ti, SM 12.0, 36 SMs, 32 MiB L2. Native host 4426ccea
with workers b29ccf13 and 1cf98abf, CUDA 13, CUTLASS and FlashInfer
activation headers. We used the [matched SGLang 1.0.0 setup](../sglang/README.md)
on the original SmolLM2-1.7B-Instruct BF16 checkpoint with full reductions,
BF16 KV, greedy generation, no pruning, no speculation and no prefix reuse.
Both services ran with four 1024-token slots. The 5328 MiB process-group
budget also constrained native plan selection. Sampling every 20 ms
can miss transient peaks.

## Four simultaneous requests

We explicitly enabled single-copy storage and measured prefill views on
both workers. The synthetic probe used 256 rows and the cap was 1352 MiB,
the largest previously observed grant under this budget. Both workers
used the same descriptor and selected `prefill-measured-256-1352mib`.
The order was old, SGLang, new, new, SGLang, old with one process at a time.
Each worker had a separate timing cache. The old cache had one preliminary
run. The new cache started empty. The client excludes the warm-up burst.
Each cell compares new MuxRT / SGLang on eight measured bursts.

| First service | Input tok/s | Gain | Decode tok/s | Gain | Peak MiB | Correct / 32 |
|---|---:|---:|---:|---:|---:|---:|
| SGLang | 10163.61 / 9074.98 | 12.00% | 528.77 / 449.33 | 17.68% | 5134 / 5328 | 21 / 21 |
| MuxRT | 10146.64 / 8969.24 | 13.13% | 529.51 / 449.21 | 17.87% | 5134 / 5328 | 21 / 21 |

Both orders met the point-estimate thresholds. Paired 95% intervals
for input were 10.36–13.56% and 8.94–17.41%. Decode intervals were
17.05–18.41% and 17.02–18.54%. In the first order mean streaming
TTFT was 26.00 ms native versus 24.58 ms reference. Input throughput
uses separate one-token requests. The correct tasks agreed. The add/1
and sort/6 outputs differed before EOS. This panel cannot establish
general quality parity.

## What changed

All native token IDs matched across the four recorded starts. The old
worker reached 10091.50 and 10081.40 input tok/s, with 530.65 and 525.43
decode tok/s. It too cleared the point estimates against these reference
rates. The 0.7% difference in native input speed is small and cannot
be attributed to faster execution of the new candidate.

The two timing summaries contain the four site savings from the load
probe, chosen view counts and request panel medians in the 257–264 bucket.
Site order is QKV, output, gate/up, down. Negative entries indicate no
measurement. Candidate order is panel cuBLAS, full cuBLAS, 32 × 128,
64 × 64, then the optional SM-aligned panel. The new gate/up candidate
used 3072 rows (12 MiB scratch) instead of 4096 (16 MiB), with a final
1024-row strip. It measured 556.67 µs versus 551.94 µs for the original
32 × 128 tile. The original won. Fixed scratch reservations stayed
unchanged. At load time the new worker retained 24 down matrices where
the old retained 12 gate/up matrices. Both retained 24 QKV and one
output matrix. Fresh calibration can produce either placement, as
shown in restart.json.gz. Four misses and four hits had median load
times of 1728.09 and 1572.23 ms respectively. This check also exercised
a truncated timing file, a reduced grant and a return to the initial grant.

## Stock plugin cross-check

With a fresh cache and the unmodified descriptor, explicit
`muxrt tune` on a separate seed selected 1056 MiB. That layout took
501957 µs to complete the calibration batch versus 505377 µs at
1352 MiB. The larger grant produced the first outputs 644 µs sooner
during calibration. In a separate native-only launch on the holdout
requests the chosen plan reached 9891.8 input tok/s and 526.76 decode
tok/s at 4846 MiB. All generated IDs matched the explicit layout.
There was no paired SGLang run for this stock selection.

## Reproduction

Follow the [streaming setup](../sglang/README.md#replay) with the two
worker builds and a separate cache per build. In each disposable
installation, set `bf16_single_copy` and `bf16_prefill_cache` to true,
`bf16_prefill_probe_tokens` to 256 and `bf16_prefill_max_mib` to 1352
in plugins/plain/plugin.json before importing. Set BIN and OLD to the
new and old native executables. Use an empty OUT for new data. Run only
the checker with OUT pointing at this directory to audit the archive.

```bash
T=replays/benchmarks/native_stock
MODEL="$HOME/models/SmolLM2-1.7B-Instruct"
PROFILE=extensions/dense-cuda/plain/plugin.json
opts=(--isolate-first --width 4 --budget-mib 5328 --seed 93624173 --sequence-profile "$PROFILE")
export MUXRT_CPU_PLACEMENT=pair
mkdir -p "$OUT"
for name in before-muxrt bf16-sglang bf16-muxrt bf16-reverse-muxrt bf16-reverse-sglang after-muxrt
do
  case "$name" in
    *sglang) engine=(--sglang) ;;
    bf16*) engine=(--binary "$BIN"); export MUXRT_CACHE="$OUT/new-cache" ;;
    *) engine=(--binary "$OLD"); export MUXRT_CACHE="$OUT/old-cache" ;;
  esac
  python "$T/client_burst.py" "$MODEL" "$OUT/$name.json" "${opts[@]}" "${engine[@]}"
done
python "$T/check_client_burst.py" "$OUT" "$MODEL" bf16 --sglang --engine-target "${opts[@]}"
python "$T/bf16_view_restart.py" "$BIN" "$MODEL" "$OUT/restart.json" --budget-mib 5328
```

For the separate stock check, use a clean install STOCK and cache.
The [stock replay](../automatic-views/README.md#reproduction) describes
the calibration and holdout seeds.

```bash
export MUXRT_CACHE="$OUT/stock-cache"
python "$T/profile_layouts.py" "$STOCK" "$MODEL" "$PROFILE" 5328 \
  --prepare-bundle "$OUT/bundle" > "$OUT/stock-calibration.json"
python "$T/client_burst.py" "$MODEL" "$OUT/stock-muxrt.json" "${opts[@]}" \
  --binary "$STOCK" --calibrated-bundle "$OUT/bundle"
```
