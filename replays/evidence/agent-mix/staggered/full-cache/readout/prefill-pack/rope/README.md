# Per-model rotary table and decode staging

The full-window CUDA worker at 68804e92 builds a 1,024 by 64 table of
float pairs with BF16-rounded sine and cosine. Every layer indexes it
by absolute token position. The 512 KiB table removes repeated decode
trigonometry and the per-span coefficient launch. Prefill writes K/V
directly into pages. K/V staging now holds two independent decode rows.
The KV cache itself remains 288 MiB. The raw workspace reduction is
2 × (2048 − 2) × 1024 × 4 − 524288 = 16,236,544 bytes per instance.

## Resource checks

All grants below are device resident MiB before the 16 MiB work grant.
The device plugin rounds each full allocation up independently. Both
models served alternating pairs in the same service on an RTX 5060 Ti.
Each generated ID matched its single-model run. The test uses the
default descriptor for both precisions in this co-resident service.

| Qwen3-4B | Previous isolated | Current isolated | Previous shared | Current shared |
|---|---:|---:|---:|---:|
| BF16 | 11293 | 11278 | 9997 | 9982 |
| NVFP4 | 5728 | 5712 | 4766 | 4751 |

The fixture traverses every position in both sessions in permuted order
with shuffled physical pages. It compares all decode Q, K and V floats
against independent direct computation and verifies the BF16 prefill
outputs and page writes. Grouped service tests exercise graph reuse,
cooperative pause and resume, sampling and compact terminal rows.

## Timing

Each CUDA graph contains 36 rotary kernels. We changed positions between
trials, warmed up both graphs, alternated measurement order and timed
100 replays per sample with CUDA events. Medians over 20 samples in
microseconds per graph are 57.34 direct and 51.24 cached for one row,
55.31 direct and 49.51 cached for two. This isolates the rotary launches.

The [previous service comparison](../sum/bfproj/deployed/README.md)
supplies the controls and checkpoint identities. The BF16 runs use
full reductions in both engines. NVFP4 uses the default policy. Incoming
throughput includes scheduling through the first token of a 960-token
request. Ongoing throughput measures the other request during overlap.

| Precision | Engine | Incoming tokens/s | Ongoing tokens/s |
|---|---|---:|---:|
| BF16 | vLLM 0.35.0 | 4654.39 | 42.19 |
| BF16 | Previous MuxRT | 5174.53 | 47.97 |
| BF16 | Cached MuxRT | 5134.38 | 47.85 |
| NVFP4 | vLLM 0.35.0 | 16718.04 | 106.32 |
| NVFP4 | Previous MuxRT | 18972.33 | 118.10 |
| NVFP4 | Cached MuxRT | 19199.62 | 117.34 |

Both precisions exceed the archived matched vLLM rates on this workload.
The separate service runs do not establish an end-to-end improvement
over the previous MuxRT build. All 20 timing and 256 quality streams
match the previous build in full. BF16 retains all correct vLLM items.
The NVFP4 strict gate still reports six unique misses.

## Reproduction

Use the linked replay's CUDA 13 environment, BF and FP checkpoints,
and identical full and base CLI installation steps. Run GPU jobs alone.

```sh
T=replays/benchmarks/native_stock
I=src/plugins/devices/cuda/native/include
nvcc -std=c++17 --default-stream per-thread -O3 -arch=sm_120f -I"$I" "$T/rotary_decode.cu" -o "$work/profile"
"$work/profile"
python3 -m tests.plugins.native_paged_attention
python3 -m tests.plugins.native_pair_cache "$work/base/plugins/qk-norm/worker" "$BF" "$FP"
python3 -m tests.plugins.native_auto_layout "$base" "$BF" "$FP"
for mode in bf16 nvfp4; do
    model=$BF
    cli=$full
    if [ "$mode" = nvfp4 ]; then model=$FP; cli=$base; fi
    python3 -m tests.plugins.native_grouped "$cli" "$model"
    python3 "$T/prefill_slice.py" "$model" "$cli" "$work/$mode-timing-final.json" --staggered --mixed --slice-ms 0
    python3 "$T/prefill_slice.py" "$model" "$cli" "$work/$mode-quality-final.json" --staggered --mixed --slice-ms 0 --quality
    python3 "$T/prefill_slice.py" "$model" "$cli" "$work/holdout/$mode-quality-final.json" --staggered --mixed --slice-ms 0 --holdout
done
python3 "$T/check_rotary_table.py" bf16 "$BF"
python3 "$T/check_rotary_table.py" nvfp4 "$FP"
```

The last commands audit the committed receipts. NVFP4 exits nonzero
after the stream comparison because the item retention gate stays open.
