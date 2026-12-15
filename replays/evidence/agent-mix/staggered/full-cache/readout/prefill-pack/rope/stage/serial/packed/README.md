# Eight-column NVFP4 projections on SM120

Qwen3-4B-NVFP4 uses its original E2M1 codes, E4M3 scales and checkpoint
global scales. Commit 8bd2cc46 reuses the existing 5,589 MiB QKV and
gate/up layout for up to eight input rows. One- and two-row decode
keep their specialized launches. The causal attention path is unchanged.
A compact terminal gate/up product can use the cached layout even
when the full prompt is longer than eight tokens.

## Arithmetic and short calls

In the CUDA fixture, two shapes, four seeds and eight widths matched
non-split cuBLASLt bit for bit with no change to the output guard.
A private worker also ran cuBLASLt on the same packed input immediately
after each eligible prompt projection. Every one of 438,681,600 BF16
values matched across 6,552 products. The probe wrote the reference
result back and never participated in timing.

The previous worker at bbbdf55b and the new worker ran separately
in old/new/new/old order. Each process ran seven passes, dropping the
first for timing. All first tokens agreed including warmup. Listed
times are medians of 12 sums of request-to-first-token times per arm,
with a pair measured through completion of both requests. A pair of
single tokens takes the decode path and is excluded from the span sums.

| Total rows | Sessions | Previous ms | Current ms | Reduction |
|---|---:|---:|---:|---:|
| 2–8 | 1 | 58.6775 | 56.5580 | 3.61% |
| 3–8 | 2 | 51.3320 | 49.4070 | 3.75% |
| 9–17 | 1 | 76.0225 | 76.9655 | -1.24% |
| 9–17 | 2 | 77.7290 | 78.3055 | -0.74% |

The 9–17 row controls use the same cuBLASLt routing in both workers.
The narrow result does not establish an overall improvement over the
previous MuxRT build.

## Same-checkpoint service runs

The [single-request setup](../README.md) and frozen vLLM 0.35.0 control
use greedy decoding, BF16 KV, two sessions, no pruning, no speculation
and no prefix reuse. All 2,048 serial and all staggered timing tokens
matched vLLM. First-token phase boundaries include different host costs.
Rates are tokens/s on a single RTX 5060 Ti. Quality retention is open.

| Engine | Serial prompt | Serial decode | Client | Mixed incoming | Mixed ongoing |
|---|---:|---:|---:|---:|---:|
| MuxRT | 20672.86 | 125.41 | 122.17 | 19241.95 | 117.71 |
| vLLM | 15671.50 | 113.92 | 110.46 | 16718.04 | 106.32 |

## Accuracy

All 128 mixed quality streams matched the earlier MuxRT worker.
Original scores were 24/32 short and 4/32 lookup. Independent scores
were 24/32 and 14/32. The original lookup set repeats 16 inputs twice.
The table lists unique IDs answered correctly by each vLLM control
and missed by MuxRT. The two vLLM compilation caches use the same
model. A cap of zero selects the unmodified scheduler budget.

| Compilation | Cap | Original misses | Independent misses |
|---|---:|---|---|
| Original | 0 | None | None |
| Original | 128 | None | None |
| Original | 320 | 25 | None |
| Fresh | 0 | None | lookup/2 |
| Fresh | 128 | add/6, 5, 25, 35 | lookup/27 |
| Fresh | 320 | 25 | None |

## Replay

Use PREVIOUS and CURRENT for the two default CLI installations with
the SM120 image and cuBLASLt support. Use a fresh absolute work folder.
Run the GPU commands sequentially. The last command audits the
committed receipts and exits nonzero for the six outstanding IDs.

```sh
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
mkdir -p "$work/holdout"
python3 -m tests.plugins.native_paged_attention
python3 -m tests.plugins.native_grouped "$CURRENT" "$FP"
python3 "$T/short_fp4.py" "$CURRENT" "$work/probe"
python3 "$T/short_fp4.py" "$work/probe/bin/muxrt" "$work" --model "$FP"
python3 "$T/tail_replay.py" "$FP" "$PREVIOUS" "$CURRENT" "$work/ab.json" --short
python3 "$T/prefill_slice.py" "$FP" "$CURRENT" "$work/nvfp4-serial.json" --serial --slice-ms 0
python3 "$T/prefill_slice.py" "$FP" "$CURRENT" "$work/nvfp4-timing-final.json" --staggered --mixed --slice-ms 0
python3 "$T/prefill_slice.py" "$FP" "$CURRENT" "$work/nvfp4-quality-final.json" --staggered --mixed --slice-ms 0 --quality
python3 "$T/prefill_slice.py" "$FP" "$CURRENT" "$work/holdout/nvfp4-quality-final.json" --staggered --mixed --slice-ms 0 --holdout
python3 -m unittest discover -s "$T" -p 'test_*.py'
python3 "$T/check_short_fp4.py" "$FP"
```
