# Does the same input give the same next token?

Both engines ran the same 256 one-token requests on the RTX 5060 Ti.
Eight blocks rotate four lengths of development prompt 212 and four preceding
inputs (identical, 16 tokens, different content of equal length, 512 tokens).
The last three use prompt 393, repeating its tokens as needed. Each target
therefore appears 32 times as the second request of a pair.

| Target tokens | Flare graph | Distinct top-five results | Immediate pairs with changed scores | Immediate pairs with changed winner |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 128 | 1 | 0/8 | 0/8 |
| 129 | 256 | 26 | 8/8 | 0/8 |
| 256 | 256 | 32 | 8/8 | 0/8 |
| 297 | 512 | 32 | 8/8 | 2/8 |

Immediate pairs reuse the identical input back to back. Both changed winners
were unique on both calls. No immediate pair changed its observed graph path.
The instrumented Flare run exposes only the top five. It does not establish
the cause of variation or a causal effect of the preceding request.

MuxRT compared all 248,320 FP32 scores of each repeat against the first
occurrence of that input. Across 10 distinct inputs and 246 repeats there
were zero bit differences. This checks repeatability within each engine.
Task accuracy, arithmetic equivalence and performance remain open.

Run `bash check.sh` here to rebuild the report from the archived observations.
Raw logits are discarded during collection. For a fresh native run with CUDA,
nlohmann/json and the frozen inputs, set CUDA_HOME and run
`bash native.sh "$MODEL" "$LAYOUT" "$QUESTIONS" "$GPU_UUID"`.
For Flare use the [observer setup](../request-graphs/) on a fresh server,
then `bash ../request-graphs/collect.sh 18873 "$QUESTIONS" "$MUXRT_BIND_LOG" order`.
Run the engines separately. The nine original shards passed verification
after each run.
