# NVFP4 projection selection on RTX 5060 Ti

This diagnostic changes only private copies of the FlashInfer tuning
cache. The original vLLM controls remain in all performance and accuracy
gates. No alternate cache is used for production or speed comparisons.

## Controlled 320-token replay

We kept the [same MuxRT experimental worker](../../README.md) with
16/16-warp normalization and filled prefill chunks. vLLM 0.35.0 reused
the same compiled model artifact, checkpoint, GPU and generation settings
throughout. The host observer verified every scheduled step. Of the
64 entries in the managed tuning cache, the first intervention changed
one 256-row bucket for the MLP down projection from tactic 19 to 12.
The second retained that change and switched the attention output
projection's 256-row bucket from 19 to 8. The alternative tactic IDs
came from the corresponding 512-row entries on this machine.

| vLLM cache | Original first-token differences / 64 | Independent differences / 64 | Independent solo vs mixed / 32 | Original short + inventory | Independent short + inventory |
|---|---:|---:|---:|---:|---:|
| Installed | 14 | 4 | 3 | 23 + 6 | 24 + 9 |
| Down changed | 0 | 1 | 0 | 23 + 6 | 24 + 8 |
| Both changed | 0 | 0 | 0 | 23 + 6 | 24 + 9 |

The remaining difference after the first change was independent inventory
item 20. After both changes every first token and grade matched the
experimental worker. This localizes the observed discrepancy to the
projection choices for this replay. It does not imply that modified
vLLM output is more accurate. The deployed MuxRT worker retains 24 + 14
on the independent panel. The [original all-control gate](../../../README.md)
still fails.

## Isolated projections

We used all 36 layers of the public checkpoint and identical synthetic
BF16 inputs with seed 130. The first rows stay fixed across 16 shapes.
Each layer covers QKV, attention output, gate/up, down with an isolated
input and down with the gate/up output. The native call uses the worker's
packer and cuBLASLt plan. The reference uses vLLM quantization and
FlashInfer CUTLASS. For the gated case we used the fused
`silu_and_mul_nvfp4_quant` operation observed in the compiled graph.

Across 3,848,232,960 BF16 elements, the original cache produced two
differences for isolated down and 1,978 for gated down. Every active
packed byte and scale matched. Differences were confined to 156, 159,
255 and 256 rows. Switching the down bucket to 12 removed all output
differences. Each run also includes a separate SiLU then quantization
control. It changes the intermediate rounding and is excluded from the
above totals. The checker validates all 3,456 cache hits per run and the
first layer's 96 lookup samples. These describe tuner selections, not
hardware instruction traces.

## Reproduction

Use the [parent environment](../../README.md). Set FC to the original
managed cache root, typically `$HOME/.cache/flashinfer/autotune`. Use
new private directories, and run the original service and isolated
projection case before setting any cache override.

```bash
T=replays/benchmarks/native_stock
I=src/plugins/devices/cuda/native/include
ENV_ID=f83631c85a9f5786
nvcc -std=c++17 -O3 -arch=sm_120f --default-stream per-thread -I"$I" -I"$MUXRT_CUBLAS_ROOT/include" --shared -Xcompiler -fPIC "$T/projection_shapes.cu" -ldl -o gemm.so
"$VLLM_PY" "$T/projection_shapes.py" "$FP" gemm.so original.json --managed
python3 "$T/down_tactic.py" "$FC/v2/$ENV_ID" "$TMP/down" >down.json
python3 "$T/down_tactic.py" "$TMP/down/v2/$ENV_ID" "$TMP/both" --output-projection >both.json
FLASHINFER_AUTOTUNE_CACHE_DIR="$TMP/down" "$VLLM_PY" "$T/projection_shapes.py" "$FP" gemm.so alternative.json --managed
python3 "$T/check_projection_shapes.py" "$FP"
```

Repeat the parent 320-token vLLM dispatch and profile commands for
both panels with each isolated cache root. The checker reads archived
receipts, verifies compiler and checkpoint fingerprints and compares
the unchanged native results. The cache identity and tactic IDs are
specific to this local installation.
