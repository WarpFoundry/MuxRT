# Numerical policy and installed session checks

The installed experimental matrix worker passed streaming, cancellation and scored resumption on a single RTX 5060 Ti. Reproduce with the [matrix instructions](../../../../../extensions/mixed-moe/matrix/). Run `bash check.sh` here to check the records. The default worker and the two experimental workers were built separately and inspected against the same pinned AxonMill plan. All three passed the plan checks and rejected foreign policy tags. The matrix worker also rejected a missing policy and an A4 plan.

The matrix fixture comes from the three warmup prompts in the [earlier service run](../mixer-schedule/). The 128- and 512-token results differ from the default worker. The old shared descriptor could not distinguish those policies. The new descriptor adds only a sibling field to the plan. The [hashes](binaries.sha256) include the original host as control and the first direct stream build as verifybin.

* All 48 output IDs and the preceding stream deltas matched the matrix fixture. The first delta of a new request arrived before cancellation. The service acknowledged the cancellation and emitted the terminal cancellation result. The next 16-token generation matched the initial probe. GPU identity is redacted in the log.
* At 16, 128, 512, 513 and 1,009 input tokens, resuming after outputs one and eight reproduced both prefixes, positions, all 16 IDs and all log probabilities. This tests continuity across multiple calls with the same prompt boundary. Full-history recomputation is a separate test.

## Development screen

The isolated router patch applied inside extensions/mixed-moe at e7092ae7 uses a single BF16 matrix accumulation chain for the router on spans of 128 or more and a separate shared gate. The [frozen development protocol](../routed-activation/) yielded 241/384 correct. It missed 22 and 18 questions that Flare answered correctly in its two passes, including 14 correct in both. The previous matrix policy scored 249/384 with six such misses. Reject this change. The held-out questions were excluded.

## Incremental versus full-history computation

**Six of nine lengths failed strict recomputation.** At the second prediction after prompts of 127, 128, 129, 256, 511 and 1,009 tokens, appending the generated token to the prompt and recomputing in bulk changed every FP32 vocabulary score. The winning ID also changed at 127 (70182 to 87392) and 256 (220 to 16). The stream harness still reports an error on each mismatch. The 16-, 512- and 513-token prompts matched all three predictions at all 248,320 positions.

The diagnostic resets a second session and reruns the original prompt chunks followed by one-token decode grants on the same history. At every failing position that replay matched the incremental scores bit for bit. A change of execution schedule is sufficient to trigger divergence in these examples. This does not identify which arithmetic operation first diverged. No alternate replay counts as passing the strict test.

Use the native matrix build command from [check-matrix.sh](../../../../../extensions/mixed-moe/check-matrix.sh) with the installed descriptor. The following requests use synthetic inputs. The harness stops each failing request at its first mismatch. Extract the diagnostic objects from stderr and compare them with [delta.jsonl](delta.jsonl).

```sh
jq -nc '16,127,128,129,256,511,512,513,1009 | . as $n |
  {input_ids:[range(0;$n)|(.%97)+16],max_new_tokens:3,verify_recompute:true}' > rec-input
"$STREAM" "$MODEL" "$LAYOUT" --execution "$DEPLOY/package/plugin.json" "$GPU_UUID" \
  <rec-input >result.jsonl 2>result.log
grep '^{"different_scores"' result.log | cmp - delta.jsonl
```
