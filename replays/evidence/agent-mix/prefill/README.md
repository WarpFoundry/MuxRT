# Shorter prompt turns on a shared GPU

The [two-model replay](../dual/README.md) found long speech waits near
the start of chat requests. On the same RTX 5060 Ti 16 GiB we ran
rc13 (f902908a, Linux archive SHA-256
`101c0241e1b939d89064c30bb1c0932676aa57b48a90b5aae0bbcc935198a8e1`).
The [generation option](../../../../extensions/dense-cuda/README.md#sharing-the-gpu-during-prompt-processing)
belongs to the native generation session. It leaves device grants and
the scheduler unchanged.

## Controlled overlap

The client sent Whisper-tiny an 11 s clip 10 ms after starting each
Qwen3-4B prompt. The shared scheduler gave speech priority 4 and chat
priority 0. All three caps ran on all 16 prompts in three rotated orders.
The [service traces](overlap.json.gz) include phase, dispatch and finish
in microseconds and work units. Speech latency starts at the planned
arrival. Chat latency includes completion of a one-token request.

| Cap | Speech median | Speech maximum | Mean first token | Speech started between turns / split prompts |
|---|---:|---:|---:|---:|
| Default 256 | 110.5 ms | 145.9 ms | 94.1 ms | 0 / 0 |
| 128 | 79.4 ms | 86.8 ms | 136.4 ms | 36 / 36 |
| 64 | 50.8 ms | 56.9 ms | 134.1 ms | 45 / 45 |

## Periodic speech during full generation

We repeated the 300 ms [stress schedule](../dual/README.md) with fresh
processes in default, 64, 64, default order. Each arm had 120 speech
requests and 32 completions of 64 tokens. All matched their isolated
native tokens or normalized transcript. Both arms peaked at 8,996 MiB
in the sampled process groups.

| Cap | Pooled speech P99 | Speech maximum | Mean chat tokens/s |
|---|---:|---:|---:|
| Default 256 | 85.27 ms | 103.58 ms | 43.57 |
| 64 | 52.83 ms | 57.68 ms | 42.86 |

The 64-token cap reduced speech P99 by 38.0% and chat throughput by
1.6% in these runs. It remains opt-in given the higher mean time to the
first token under forced overlap. Two trials on repeated audio do not
guarantee a deadline. This comparison uses the same build on both arms.

## Regression and reproduction

[Shared generation](shared.json.gz) reached batch width two on three
models and matched 3,072 tokens. [Full context](capacity.json.gz)
matched the original Qwen3-4B outputs with 16 prompt turns, including
the repeated two-session KV reuse check. [Omni and DDPM](modal.json.gz)
matched rc9 outputs. The joint Omni request used three prompt turns.

Use a new two-plan deployment with Qwen3-4B and whisper-tiny imported
under their model names, both prewarmed. Use the [dual workload](../dual/README.md)
environment. The native arm ignores the three external adapter arguments.

```bash
T=replays/benchmarks/native_stock
BIN="$ARCHIVE/bin/muxrt"
export MUXRT_LOCAL_STORAGE=reference
CAT="$DEPLOY/catalog.json"
"$BIN" resolve "$DEPLOY/deploy.json" > "$CAT"
"$BIN" prepare "$CAT"
python3 "$T/prefill_overlap.py" "$BIN" "$CAT" "$MODELS" "$JFK" overlap.json
for trial in base1 cap1 cap2 base2; do
    opts=()
    if [[ "$trial" == cap* ]]; then opts=(--prefill-chunk 64); fi
    python3 "$T/dual.py" native "$BIN" "$CAT" "$MODELS" "$JFK" - - - "$trial.json" --period 300 "${opts[@]}"
done
python3 "$T/shared.py" "$BIN" "$MODELS" replays/evidence/native-multi/*/a1.json.gz --prefill-chunk 64 > shared.json
python3 "$T/modal.py" "$ARCHIVE" "$MODELS/Qwen2.5-Omni-3B" "$MODELS/ddpm-cifar10-32" "$JFK" --prefill-chunk 64 > modal.json
python3 "$T/dense_capacity.py" "$BIN" "$DEPLOY" --prefill-chunk 64 > capacity.json
gzip -n {overlap,base1,cap1,cap2,base2,shared,modal,capacity}.json
python3 "$T/check_prefill.py" .
python3 -m tests.plugins.native_generation
```
