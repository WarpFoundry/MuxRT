# Combined prefill execution on RTX 5060 Ti

This isolated candidate combines the [split mixer](../mixer-stages/)
with the [dense and routed matrix paths](../joint-prefill/) on 89dc317b.
It preserves terminal KV writes and repacks the final query separately
because packed MXFP8 scratch has a separate scale plane. The mixer uses
four partitions through 128 prompt rows and three beyond. The final
shared expert and vocabulary projection consume BF16 inputs. Decode uses
the direct input path. This tests one configuration across the panel.
It does not establish equivalence to Flare's internal arithmetic.

## Reproduction

Both executables use the same SM120a target, original nine shards,
[host input cache plan](../input-cache/), E4M3 KV, W4A16 routed experts,
greedy selection and one request at a time. The trial ran first. The
control finished compiling during trial startup and initial warmup.
No holdout prompts were used. Run `bash check.sh` to recompute the reports.
For a fresh run with CUDA_HOME and nlohmann/json on the include path use

```sh
systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 \
    bash replay.sh "$MODEL" "$LAYOUT" "$QUESTIONS"
```

The input starts with seven cycles of one fixed prompt per length from
the archived input cache probe. It ends with the frozen development set.
Each process retains expert placement and resets sequence state between
requests. The timing table uses the last five cycles. Each cell lists
median first step in ms and median tokens/s over 15 subsequent steps.
These native harness timings include readback and host processing.
They do not measure client TTFT or device-only prefill. All 21 timing
requests produced different continuations between builds, so decoding
can route to different experts. No service or Flare speed claim follows.

| Native stream | 16 | 128 | 512 |
|---|---:|---:|---:|
| Control | 30.67 / 75.53 | 149.00 / 72.86 | 615.29 / 67.32 |
| Combined | 60.05 / 76.00 | 131.24 / 73.07 | 512.20 / 67.89 |

## Decision

**Keep the production dispatcher.** The [development panel](panel.json)
reproduced all 384 control answers. The trial changed 55, losing 25 correct
answers and gaining 12. Accuracy dropped from 245 to 232. Among questions
both independent Flare passes got right, control missed nine and the trial
missed 16. Across the same 384 distinct requests, median first-step latency
rose from 472.02 to 489.06 ms, with only 144 faster under the candidate.
See [paired timings](comparison.json). Zero new file loads after preload
does not exclude transfers from host memory.
