# Mixed prefill on the full SM120 gate cache

Worker a152e83a increases the opt-in mixed BF16 cap from 128 to 256
on the 36-layer gate cache. The change reduces the number of launches
and weight passes for a long prompt. It leaves other BF16 layouts,
NVFP4 and ordinary generation unchanged. The 960-token prompt uses four
turns of 240 and each 796-token lookup uses four turns of 199. Each
shared forward also advances one decode token. A request can select
the earlier cadence with `prefill_chunk=128`.

## Single RTX 5060 Ti, Qwen3-4B

We repeated the [staggered replay](../README.md) on the new worker and
reused the archived vLLM 0.35.0 default and 128 controls. The additional
BF16 256 control used the same asynchronous script. Each precision uses
matching model files, greedy generation, BF16 KV with 16-token pages,
288 MiB of KV storage, no pruning, no prefix reuse and no speculation.
One warmup pair precedes five timed pairs. The first request generates
48 tokens from 32. After 110 ms a second generates eight from 960.

| Precision and policy | Incoming TTFT ms | Input tok/s | Ongoing tok/s | Longest gap ms | Total ms |
|---|---:|---:|---:|---:|---:|
| BF16 vLLM default | 204.61 | 4691.85 | 42.17 | 165.40 | 1140.77 |
| BF16 vLLM 128 | 242.97 | 3951.04 | 46.56 | 26.49 | 1035.29 |
| BF16 vLLM 256 | 216.79 | 4428.19 | 44.12 | 45.81 | 1091.68 |
| BF16 MuxRT previous 128 | 207.54 | 4625.70 | 50.58 | 26.20 | 951.19 |
| BF16 MuxRT 256 | 181.75 | 5281.95 | 48.00 | 45.49 | 1001.47 |
| NVFP4 vLLM default | 57.42 | 16718.04 | 106.32 | 41.98 | 455.40 |
| NVFP4 vLLM 128 | 112.39 | 8541.38 | 113.80 | 14.11 | 432.27 |
| NVFP4 vLLM 320 (output drift) | 69.28 | 13856.41 | 117.37 | 15.87 | 420.34 |
| NVFP4 MuxRT 320 | 51.01 | 18821.68 | 117.96 | 17.86 | 407.07 |

Columns are medians. Input rate divides 960 by incoming time to first
token including the wait for admission to a shared forward. Ongoing
rate divides 47 by seconds between first and last generated tokens.
MuxRT measures internal step completion. vLLM measures Python delivery.
These service measurements include scheduling and API overhead.
They cannot isolate kernel throughput. MuxRT caps each prompt whereas
vLLM budgets all scheduled tokens. The larger BF16 cap improves incoming
latency at the cost of longer decode interruptions and slower completion
against the previous native cap. Both native timing streams match
default vLLM in every trial. The NVFP4 320 control differs from default
vLLM on the ongoing stream starting at token 39.

## Quality and remaining failure

Each engine answered 32 short tasks alongside two rounds of 16 lookup
tasks. We score through the first stop marker. BF16 scored 28/32 short
and 26/32 lookup under all four policies. Scored answers matched the
default and 256 vLLM controls. Against 128, two wrong lookup answers
differed. Full 64-token streams can diverge past the stop marker.

NVFP4 scored 24/32 and 4/32, identical to default and 128 vLLM.
The 320 vLLM control scored 23/32 and 6/32. MuxRT solved sort/2 but
missed lookup 25 in both rounds. It emitted “仓库25有842箱。” where
the prompt requires only “842”. Default vLLM returned the same sentence.
The scorer gives no credit for extra text. Append `--require-parity`
to the checker below to reproduce the failure. This gate requires
passing every item solved by any control.

## Reproduction

Use the [parent environment and checkpoints](../README.md).
Run each process separately. The checker reads the archived receipts.
To replace them with fresh results, gzip the six output files with
their names below and point `--candidate` at that directory with the
new worker hash. The BF16 cap also enables the vLLM 256 comparison.
The original checker invocation still audits the historical worker.

```bash
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
for mode in bf16 nvfp4; do
  model="$BF"
  if [ "$mode" = nvfp4 ]; then model="$FP"; fi
  for task in timing quality; do
    flags=()
    if [ "$task" = quality ]; then flags+=(--quality); fi
    python3 "$T/prefill_slice.py" "$model" "$BIN" "$mode-$task-final.json" --staggered --mixed --slice-ms 0 "${flags[@]}"
  done
done
"$VLLM_PY" "$T/staggered_vllm.py" "$BF" bf16-vllm-256.json --cap 256
"$VLLM_PY" "$T/staggered_vllm.py" "$BF" bf16-quality-vllm-256.json --cap 256 --quality
python3 "$T/check_staggered.py" "$BF" "$FP" --bf16-cap 256 \
  --candidate replays/evidence/agent-mix/staggered/full-cache \
  --worker 7a219ccb6977d1fb239f899ed090acf352dbf84299002b1f43db02373b7d7357
```
