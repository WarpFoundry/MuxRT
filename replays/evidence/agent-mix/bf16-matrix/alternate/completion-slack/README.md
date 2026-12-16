# Four-way BF16 calibration with a completion tolerance

The host compared unmodified plugins from 1cf98abf with
`compare_profiles` and a tolerance expressed as an integer percent.
Only the overall pool budget was configured, 2884 MiB for Qwen3 and
5328 MiB for SmolLM2. These are the SGLang peaks in the earlier
[automatic views experiment](../automatic-views/README.md).
No storage profile, layout, view cap or synthetic probe length was
pinned. The calibration command is still explicit.

We used the [matched SGLang 1.0.0 protocol](../sglang/README.md)
on one RTX 5060 Ti, full BF16 reductions and BF16 KV, four slots,
greedy sampling, no prefix reuse, pruning or speculative decoding.
The native build included CUTLASS and FlashInfer activation headers.
The client interleaved one-token probes with 64-token streams on
eight groups of four questions. Isolated input throughput and streaming
decode throughput are separate metrics. Process-group peaks were
sampled every 20 ms and can miss shorter spikes.

Each experiment started with a fresh native cache and import.
Calibration used the first four requests from seed 94724631 at 64 tokens.
The first experiment used 1% and evaluation seed 93624173. After seeing
the first results, we ran a sensitivity check with 2% and a new
evaluation seed, 20261217. Calibration measurements and GPU conditions
can vary across starts. Changes between experiments cannot be assigned
to the tolerance alone. The 1% run preceded a shared-pool tie-break
correction in 77fe0213. The final binary resolved both cached reports
to the same samples recorded by those launches. The 2% run used the
final binary throughout.

## Calibration

The host first minimizes overrun. Here no deadlines were set.
Among measured layouts within the specified percentage of the best
completion time, it minimizes the interval to the last first output.
Times below are in microseconds for one four-request batch.

| Tolerance | Checkpoint | Fastest total | Selected total | Selected first | Selected layout |
|---|---|---:|---:|---:|---|
| 1% | Qwen3-0.6B | 210284 | 212277 | 8028 | prefill-measured-256-28 |
| 1% | SmolLM2-1.7B-Instruct | 503602 | 503602 | 26827 | prefill-measured-256-1056mib |
| 2% | Qwen3-0.6B | 197445 | 197445 | 6414 | prefill-measured-256-588mib |
| 2% | SmolLM2-1.7B-Instruct | 505817 | 506733 | 26030 | prefill-measured-256-1352mib |

The 1% SmolLM2 run excluded the 1352 MiB layout at 509178 µs.
Its first output took 26069 µs. In the second experiment that layout
was within 1% even though we allowed 2%. A fresh calibration changed
the ranking. These measurements cannot justify a universal tolerance.

## Holdout results

Each pair lists the SGLang-first run followed by the MuxRT-first run.
Rates are percentage gains over SGLang. Exact scores show MuxRT then
SGLang. The gate requires retaining every correct reference answer.

| Tolerance | Checkpoint | Input gain | Decode gain | Peak MiB native / reference | Exact / 32 | Both orders pass |
|---|---|---:|---:|---:|---:|---|
| 1% | Qwen3-0.6B | 66.77 / 35.73 | 19.73 / 17.60 | 2062 / 2884 | 17 / 17 | Yes |
| 1% | SmolLM2-1.7B-Instruct | 7.04 / 9.13 | 17.04 / 18.30 | 4846 / 5328 | 21 / 21 | No |
| 2% | Qwen3-0.6B | 77.48 / 71.57 | 17.55 / 17.01 | 2318 / 2864–2884 | 17 / 17 | Yes |
| 2% | SmolLM2-1.7B-Instruct | 11.58 / 9.25 | 16.59 / 17.01 | 5134 / 5328 | 19 / 20 | No |

Qwen3 matched through EOS in all comparisons. SmolLM2 differed before
EOS on add/1 in both experiments. The correct sets agreed on the first
seed. On the second seed both launch orders lost add/1. A speed gain
cannot compensate for that loss.

## Reproduction

Use the environment from the linked SGLang protocol. For each model and
tolerance, set OUT to a fresh directory and BIN to the release CLI with
the stock descriptors. For SmolLM2 use the plain plugin and budget 5328.
To recheck an archive, use the final command with OUT pointing at
the appropriate tolerance and model folder. SmolLM2 exits 1 in both.
The checker independently reconstructs the allowed group and confirms
that each service selected a qualifying measurement.

```bash
T=replays/benchmarks/native_stock
MODEL="$HOME/models/Qwen3-0.6B"
PROFILE=extensions/dense-cuda/qk-norm/plugin.json
BUDGET=2884
PCT=1
SEED=93624173
# For the sensitivity experiment use PCT=2 and SEED=20261217.
mkdir -p "$OUT"
export MUXRT_CPU_PLACEMENT=pair MUXRT_CACHE="$OUT/cache"
python "$T/profile_layouts.py" "$BIN" "$MODEL" "$PROFILE" "$BUDGET" \
  --prepare-bundle "$OUT/bundle" --completion-slack-pct "$PCT" >"$OUT/calibration.json"
opts=(--isolate-first --width 4 --budget-mib "$BUDGET" --seed "$SEED" --sequence-profile "$PROFILE")
for name in bf16-sglang bf16-muxrt bf16-reverse-muxrt bf16-reverse-sglang
do
  engine=(--sglang)
  if [[ "$name" == *muxrt ]]; then
    engine=(--binary "$BIN" --calibrated-bundle "$OUT/bundle")
  fi
  python "$T/client_burst.py" "$MODEL" "$OUT/$name.json" "${opts[@]}" "${engine[@]}"
done
python "$T/check_client_burst.py" "$OUT" "$MODEL" bf16 --sglang --engine-target \
  --completion-slack-pct "$PCT" "${opts[@]}"
```

## Reproducing the lost answer

For seed 20261217 the question asks for 82789 + 43924. The correct sum
is 126713. SGLang returned that answer and MuxRT returned 126723.
The first four generated tokens agree. The fifth is ID 33 for SGLang
and ID 34 for MuxRT. The same difference appeared in all six trials
per engine or installation (two each at widths four, two and one).

The answer directory contains these controls. The two pinned installations
used the [previous explicit view settings](../wave-panels/README.md)
and host 4426ccea. The resident control used the stock descriptor
without calibration and host 77fe0213.

| File stem | Worker | Placement | Fifth token after moving 0, 1, 2, 3, 4 tokens to input |
|---|---|---|---|
| prior | b29ccf13 | Single copy, 1352 MiB | 34, 34, 33, 34, 34 |
| fixed | 1cf98abf | Single copy, 1352 MiB | 34, 34, 33, 34, 34 |
| resident | 1cf98abf | Resident | 34, 34, 33, 34, 34 |
| sglang | SGLang 1.0.0 | Reference | 33, 33, 33, 33, 33 |

These extra single-request probes append a prefix of the original
observed output to the input and ask for the remaining tokens through
position five. The same four generated IDs precede that position in
every probe. Changing where prefill ends changes the MuxRT prediction.
The discrepancy predates this ranking change and survives switching
storage layouts. The responsible operation remains unidentified.
No probe outputs were substituted into the scored runs.

```bash
MODEL="$HOME/models/SmolLM2-1.7B-Instruct"
PROFILE=extensions/dense-cuda/plain/plugin.json
python "$T/replay_answer.py" --binary "$BIN" "$MODEL" "$PROFILE" 5328 20261217 add/1 --prefix 4
python "$T/replay_answer.py" --sglang "$MODEL" "$PROFILE" 5328 20261217 add/1 --prefix 4
```
