# Scheduling embedding lookups and causal convolution in tiles

The mixed worker now uploads one packed weight span and one scale span per
tile into existing projection scratch. Each tile shares a BF16 input across
the key and value projections. Independent channels advance their own
history in order, for both dilation 1 and dilation 3. Recurrent updates
still consume the convolution results in sequence. All state stays with
the worker and session. No manifest or host scheduling API changed.

Use the [512-row allocation](../placement-trials/broad-plan.json) and the
original nine shards on RTX 5060 Ti. Run extensions/mixed-moe/check-kv.sh
to compare both ring buffers and all outputs with one-row calls across
grants of 1 through 8 rows. Run ./check.sh here for the archived checks.
The previous worker is the span entry in [the binary list](../projection-groups/binaries.sha256).
The new worker SHA-256 is
7cee431625223d10d4e001503d39b383667eee009e5e2978d9c91cef5a6ba1ba.

## Separate CUPTI measurements

Each arm ran q4-speed muxrt 0 with CUDA injection and the 993280-byte
output marker. The TSV files group the 512-token prefill kernels by
symbol with total nanoseconds and invocation count. Each JSON file
records the spans for the three timed prompts. GPU identifiers in
the client logs were replaced with GPU-0.

| Prompt | H2D copies before → after | Bytes each arm | Kernel launches before → after |
|---:|---:|---:|---:|
| 16 | 135 → 107 | 111,779,776 | 5,075 → 4,515 |
| 128 | 469 → 245 | 308,542,976 | 39,053 → 34,573 |
| 512 | 1,462 → 566 | 713,947,136 | 155,549 → 137,629 |

The 512-token activity span decreased from 3,157 to 2,583 ms in this
trace pair. The sum of kernel durations fell from 2,115 to 2,042 ms.
Tracing can change host submission timing. Use the independent service
measurements below for client latency.

## Reproduction

Run from the MuxRT root with a built host, q4-speed release client, original
checkpoint directory and fresh temporary directory. Use a distinct WORK for
each run. Build the control from c0b333de. Use the same client in both arms.

```bash
export MUXRT_MODEL_PLUGINS="$WORK/plugins" MUXRT_LOCAL_STORAGE=reference
export MUXRT_CACHE="$WORK/cache"
e=replays/evidence/graph-checkpoint/qwen4-fp4-local
bash "$e/verify-input.sh" "$MODEL"
bash extensions/mixed-moe/build.sh "$MUXRT_MODEL_PLUGINS" "$e/placement-trials/broad-plan.json"
"$HOST" import "$MODEL" "$WORK/deploy" --context-tokens 2048 --max-sessions 1
"$CLIENT" probe-muxrt 5 "$HOST" "$WORK/deploy" >"$WORK/service.jsonl"
bash replays/benchmarks/decoder_panel/check-resume.sh "$HOST" "$WORK/deploy" --scores
bash "$e/verify-input.sh" "$MODEL"
```

Each five-round probe keeps one worker warm, with two warmups per length
in each round. The model, plan, prompts and sampling settings are fixed.
For a separate activity trace use the [CUPTI instructions](../../../../benchmarks/decoder_panel/q4-speed/).

## Service measurements

The table shows median TTFT in ms and subsequent decode rate in tokens/s.
The final three runs are listed in execution order. Each used a fresh
service. The older result is included to expose variability between runs.

| Run | 16 | 128 | 512 |
|---|---:|---:|---:|
| [Historical control](../projection-groups/span-five.json) | 167.39 / 54.80 | 828.77 / 58.08 | 2,699.06 / 46.93 |
| [Tiled](five.json) | 187.03 / 50.80 | 862.92 / 51.58 | 2,749.26 / 41.89 |
| [Control rerun](control.json) | 242.14 / 45.31 | 1,126.13 / 45.03 | 3,353.85 / 33.65 |
| [Tiled repeat](repeat.json) | 187.26 / 52.38 | 882.29 / 51.38 | 2,735.45 / 45.68 |

Both tiled runs were faster than the contemporaneous control. Neither beat
the earlier control. The reduction in copies and launches is reproducible
from these traces. The service runs do not isolate the size of a speedup.
Sampled process-tree VRAM peaked at 14,274 MiB in each run. Resource summaries
record sampling gaps. All 135 requests reproduced the historical generated
IDs and log probabilities. The separate scored resume test matched five
lengths through 1,009 input tokens. Original checkpoint verification passed
after both trials. See the frozen accuracy panels below.
The Flare columns in the diagnostic JSON reuse the earlier signed run with
different decode settings. Matched acceptance remains open.

## Frozen accuracy panels

[Both 384-question panels](accuracy.json) ran on the installed worker
from b0588260. Development scored 246 and holdout scored 247. Both raw
response streams were byte-identical to the previous span worker.
On the earlier Flare raw top-one diagnostic, 18 development and 19
holdout questions still had a correct Flare answer and an incorrect
MuxRT answer. This fails the per-question retention requirement.
