# Sharing four normalized vectors across vocabulary rows

Each warp loads a 256-channel slice from each of four inputs once
and reuses it for two adjacent vocabulary rows. Per-logit FP32
accumulation, warp reductions, BF16 rounding and greedy selection are
unchanged. This applies to four independent decode rows on the
2560-channel full-window plan. It needs no additional resident buffer.

The CUDA fixture compared all 607744 output values using the BF16
Qwen3-4B embedding matrix and four synthetic normalized inputs.
All outputs agreed bit for bit. Median time for one launch went from
1528.560 to 1405.248 microseconds on RTX 5060 Ti. CUDA events cover
eight launches per measurement, alternating order with three warmup
and thirteen measured pairs. The small readout test also checks an
odd vocabulary size and uncompressed exception tiles.

## Service comparison

Reuse the [four-request workload](../README.md) and its timing
boundaries. The BF16 candidate ran first. The NVFP4 comparisons then
ran in the order shown with the same 5897 MiB reservation. Each process
warmed one burst and measured 16. The final stock vLLM 0.35.0 run
used the normal autotuning settings and a private copy of the
[Stream-K experiment](../stream/README.md) control cache. No changes
to the model, pruning, precision or speculation between engines.

| Precision | Run | Prefill tok/s | Decode tok/s | Client output tok/s | Correct /64 |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 | New | 5975.70 | 193.78 | 165.47 | 56 |
| NVFP4 | Old A | 24013.85 | 466.49 | 423.83 | 31 |
| NVFP4 | New A | 24352.76 | 472.78 | 431.02 | 31 |
| NVFP4 | New B | 23963.48 | 474.67 | 429.97 | 31 |
| NVFP4 | Old B | 23692.01 | 465.42 | 421.80 | 31 |
| NVFP4 | Fresh vLLM | 21769.44 | 464.07 | 420.79 | 32 |

All native runs had 1008 four-way decode steps. The three new
runs preserved all 12288 archived native token IDs. NVFP4 decode
improved 1.35% and 1.99% over the previous worker. Relative to
the fresh vLLM run, decode improved 1.88% and 2.28% but missed
lookup/25. Both original vLLM controls are retained in the audit.
The union of missing successes still includes lookup/29 and lookup/31.
The BF16 candidate retained all successes from both archived controls.
This change targets decode. Prefill differences between native runs
include variation in arrival grouping. Two repeats on a single GPU
do not establish a general advantage.

## Verification

Use the same checkpoint paths and plugin profile as the parent panel.
The byte offset below applies only to the pinned BF16 checkpoint.
The audit deliberately returns nonzero while per-item retention fails.

```sh
T=replays/benchmarks/native_stock
nvcc -O3 -std=c++17 -arch=sm_120 -Isrc/plugins/devices/cuda/native/include \
    -Iextensions/dense-cuda "$T/four_readout.cu" -o "$TMP/four_readout"
"$TMP/four_readout" "$BF/model-00001-of-00003.safetensors" 20008
PYTHONPATH="$PWD/$T" python "$T/check_four_readout.py" "$BF" "$FP"
```

## Four-input dispatch across hidden sizes

Worker ec9dedcc added the 1024-channel path and moved the four-input
choice into the readout operator. Both other widths already used the
paired kernel. On RTX 5060 Ti the updated CUDA fixture compared every
score bit on the three original BF16 embedding tables with four
synthetic inputs. All matched. Median times below use microseconds per
launch in two processes. Each pair compares one vocabulary row per warp
against two. No extra resident weight cache is required for this change.

| Hidden | Vocabulary | Single row | Paired rows |
|---:|---:|---:|---:|
| 1024 | 151936 | 648.80 / 655.53 | 569.22 / 569.10 |
| 2048 | 49152 | 493.84 / 493.82 | 480.43 / 480.52 |
| 2560 | 151936 | 1554.67 / 1546.52 | 1405.46 / 1405.27 |

Build the updated fixture with the command above. The offsets here
are specific to these local safetensors files. Use the beginning of
the BF16 embedding tensor for other shards.

```sh
"$TMP/four_readout" "$Q06/model.safetensors" 35560 1024 151936
"$TMP/four_readout" "$SM/model.safetensors" 25184 2048 49152
"$TMP/four_readout" "$BF/model-00001-of-00003.safetensors" 20008
```

### Qwen3-0.6B service comparison

Each service used the same CLI, stock plugin settings, row-cache-28,
seed 408024, four requests per burst, 16 measured bursts and 64 greedy
outputs per request. The new worker retained all 4096 token IDs in
each comparison. Decode throughput rose 3.72% and 1.04%. The input
throughput changes had opposite signs. This is a small sample.

| Worker order | Input tok/s | Subsequent tok/s | All output tok/s |
|---|---:|---:|---:|
| Previous | 39150.76 | 994.27 | 881.27 |
| Updated | 39341.56 | 1031.24 | 910.31 |
| Updated | 38967.92 | 1017.79 | 898.86 |
| Previous | 39102.31 | 1007.27 | 891.17 |

For each worker, run the following command with a separate output path.

```sh
python "$T/client_burst.py" "$Q06" "$OUT" --binary "$CLI" --stream --seed 408024
```

### Matched BF16 services on Qwen3-0.6B

The separate [archived comparison](small) ran fresh vLLM 0.35.0
and updated MuxRT processes on the same RTX 5060 Ti in both orders.
Both loaded identical unpruned BF16 weights and used BF16 KV, full
reductions, four 1024-token slots, no prefix reuse or speculation,
and the same 64 prompts and 64 greedy outputs per prompt. MuxRT used
row-cache-28, an extra 636 MiB over its base. The matching KV budget
does not establish equal total memory use. Both engines solved the
same 24 questions (17 short and 7 lookups) in each order. Seed 408024
is a development regression and gives no independent quality estimate.

| Order | Engine | First window input tok/s | Subsequent tok/s | Mean TTFT ms |
|---|---|---:|---:|---:|
| 1 | vLLM | 32636.99 | 937.68 | 38.40 |
| 1 | MuxRT | 39178.75 | 1024.06 | 27.19 |
| 2 | MuxRT | 39142.98 | 1013.63 | 27.24 |
| 2 | vLLM | 33680.27 | 938.18 | 36.84 |

The client ends the first window when all four requests have a first
token. It excludes 16 and 18 early vLLM decode tokens respectively
from subsequent throughput. MuxRT had no early decode tokens. These
are whole-service comparisons, including scheduling and delivery.

```sh
python "$T/check_client_burst.py" replays/evidence/agent-mix/four/readout/small "$Q06" bf16 --stream --seed 408024
```
