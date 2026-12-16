# Resident BF16 row projection replay

On one RTX 5060 Ti, the native-chat CLI from 38e0a913 used CUDA
workers built from c148a467 (A) and dba13bd8 (B). Both used CUTLASS
and FlashInfer headers. Every service started with a fresh cache and
automatic layout selection, without an offline calibration bundle.
The reports contain the worker hashes. We reused the [previous panel](../paired-release/README.md)
and seed 20261218. This is a regression check on known prompts.

## Within MuxRT

Each checkpoint ran A, B, B, A with four concurrent requests, eight
bursts and 64 tokens per request. The checker pools times and counts
across the two runs per worker. It checks identical model files,
configuration, layout and all generated token IDs. Peak is sampled
device usage in MiB. Input counts prompt tokens through the final
first-token delivery in a separate one-output probe.

| Directory | Checkpoint | Layout | Budget | Peak A/B | Input | Decode | End-to-end |
|---|---|---|---:|---:|---:|---:|---:|
| q | Qwen3-0.6B | row-cache-28 | 2884 | 2542/2542 | −2.29% | +3.47% | +3.33% |
| sm | SmolLM2-1.7B-Instruct | row-cache-24 | 8192 | 6766/6766 | −0.61% | +1.60% | +1.50% |

The higher SmolLM2 budget exercises resident projections. It cannot
establish a gain at the tighter reference-engine budgets. The combined
change includes tile encoding, load policy and loop unrolling. This
comparison cannot separate their contributions.

## Qwen3-0.6B against SGLang 1.0.0

Both engines ran the same BF16 checkpoint, full reduction, BF16 KV,
greedy decoding, no pruning, speculative decoding or prefix reuse.
Four 1024-token slots shared a 2884 MiB budget. MuxRT used row-cache-28.
Peak samples were 2542 MiB for MuxRT and 2884 MiB for SGLang.
Sampling every 20 ms may miss transients.

| First engine | Input gain | Decode gain | End-to-end gain | Correct MuxRT / SGLang |
|---|---:|---:|---:|---:|
| SGLang | +97.46% | +17.01% | +18.96% | 17/32 and 17/32 |
| MuxRT | +64.87% | +19.19% | +20.92% | 17/32 and 17/32 |

Both orders retained every reference success. One sequence differed
before EOS in each order. This small panel cannot establish general
accuracy parity. Other checkpoints, concurrency levels, vLLM and
calibrated selection remain outside this comparison.

## Replay

From the repository root with the checkpoints and matching GPU available,
run these checks on the compressed reports.

```bash
T=replays/benchmarks/native_stock
ext=extensions/dense-cuda
ep=replays/evidence/agent-mix/bf16-matrix/alternate/streamed-rows
model="$HOME/models/Qwen3-0.6B"
sm="$HOME/models/SmolLM2-1.7B-Instruct"
python "$T/check_native_burst.py" "$ep/q" "$model" "$ext/qk-norm/plugin.json" --budget 2884 --seed 20261218
python "$T/check_native_burst.py" "$ep/sm" "$sm" "$ext/plain/plugin.json" --budget 8192 --seed 20261218
python "$T/check_client_burst.py" "$ep/sglang" "$model" bf16 --sglang --engine-target --isolate-first --check-order --budget-mib 2884 --width 4 --seed 20261218 --sequence-profile "$ext/qk-norm/plugin.json"
```

To collect new reports, set MODEL, PROFILE (plugin.json), BUDGET and
OUT for one table row. Set OLD and NEW to the respective CLI paths
with their plugins installed alongside. Use a fresh OUT each time.
For the external comparison use the second loop alone with the SGLang
environment available.

```bash
mkdir -p "$OUT"
export MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
run_burst() {
  local tag="$1"
  shift
  MUXRT_CACHE="$OUT/cache-$tag" python "$T/client_burst.py" "$MODEL" "$OUT/$tag.json" \
    --isolate-first --budget-mib "$BUDGET" --width 4 --seed 20261218 --sequence-profile "$PROFILE" "$@"
}
for tag in a b c d; do
  bin="$OLD"
  if [[ "$tag" == b || "$tag" == c ]]; then bin="$NEW"; fi
  run_burst "$tag" --binary "$bin"
done

for tag in bf16-sglang bf16-muxrt bf16-reverse-muxrt bf16-reverse-sglang; do
  if [[ "$tag" == *muxrt ]]; then run_burst "$tag" --binary "$NEW"; else run_burst "$tag" --sglang; fi
done
```
