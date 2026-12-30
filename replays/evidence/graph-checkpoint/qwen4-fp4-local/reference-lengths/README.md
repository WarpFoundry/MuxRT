# Repeated Qwen4 requests across CUDA graph sizes

The local Flare reference changed scores even when the same CUDA graph
ran on the same input. This rules out graph selection as the only cause.
The new graph IDs distinguish a second effect. On development question
8381 the one launch of a larger graph gave a different, incorrect answer.
Both effects matter for diagnosis. Neither changes the release criteria.

## Where scores change

On one RTX 5060 Ti, use the [independent GB206 deployment](../gb206-replay/)
with Flare 0.7.8, concurrency one, zero drafts and no prefix reuse. Request
one token with five logprobs. Compare the complete map from token ID to
reported score, independent of field order. Flare used seed zero,
temperature one, top-k one and top-p one. MuxRT 926f811b used greedy
temperature zero with top-k one and the [preload plan](../dynamic-preload/).
These are repeatability diagnostics. No speed result or equality of the
internal arithmetic is inferred.

* **Prefix sweep.** Truncate question 212 at 19 lengths and send each
  prefix 12 times. At 128 tokens Flare returned one score vector, at 129
  it returned 11. All six lengths above 128 showed variation. Shorter
  lengths were not uniformly stable either, with two vectors at 8 and 127.
  At all 297 tokens, three distinct IDs won outright across the repeats,
  excluding four tied results. The two engines agreed on the emitted
  token at every shorter length, even though their score vectors differed
  from the first token onward.
* **Alternating lengths.** Alternate the order of 128 and 129 each round.
  Use prefixes from questions 393 and 212, repeated token 198 and the
  suffix of 393. In the untraced run the four groups at 128 tokens gave
  2, 1, 2 and 2 distinct Flare vectors. At 129 they gave 8, 9, 12 and 6.
  The emitted token remained stable within each group.
* **Native replay.** MuxRT reproduced one score vector per input across
  all 324 requests in the two schedules. Repeatability alone cannot
  establish accuracy.

## Which graph ran

Repeat the alternating schedule in another Flare process with CUPTI.
For each request the [activity check](graphs.awk) verifies that one
complete prefill graph and a separate 16-node graph ran inside its
monotonic time window. It checks graph and node IDs, kernel names,
missing nodes and duplicates. Match the main graph's unique kernel count
to the [serialized no-draft records](../gb206-replay/graph-precision.json).
Graph IDs are local to a process. Capacity is inferred from the matching
kernel count. It can exceed the request length.

| Inferred capacity | Kernels | Requests | Distinct score vectors per input |
|---:|---:|---:|---|
| 128 | 2,043 | 47 | 1 for each of the four groups |
| 256 | 2,121 | 42 | 8 of 10, 8 of 10, 11 of 11, 10 of 11 |
| 512 terminal | 2,397 | 7 | Includes one 128-token request and six 129-token requests |

The 128 graph used 78 sorted route packing calls. The larger graphs used
78 route sort calls with separate prefix work and 31 tiled convolution
calls. Matrix kernels also changed. The trace records execution identity,
not intermediate tensors. These changes cannot isolate a responsible
kernel. Transfer counters varied even for some stable outputs.

## Why short prompts matter

Join the two original Flare passes to [archived lengths](../matrix-routes/lengths.json)
and MuxRT A16 answers using all 768 IDs. The buckets describe input length
only. The original panels had no per-question graph capture.

| Tokens | Questions | Flare ID changes | Correct twice in Flare and missed by MuxRT |
|---|---:|---:|---:|
| 1–128 | 154 | 0 | 7 |
| 129–256 | 446 | 50 | 10 |
| 257–512 | 148 | 9 | 3 |
| 513–2048 | 20 | 3 | 0 |

In a third Flare process repeat only the four short development misses
24 times each. The three remaining short misses belong to the holdout.
For 203, 4781 and 2464, all 24 calls per question used the 128 graph
and produced one correct score vector per question. For 8381, all 23
calls on that graph gave token 40. One terminal 512 call gave token 33,
also the archived MuxRT answer. No ties occurred. Keep all observations.
These selected examples serve to localize differences, never to score
a release or choose a preferred answer across runs.

## Reproduce

Use the [pinned service launch](../gb206-replay/#independent-preparation)
and the original frozen development panel. Run from this directory.
The first process serves prefix then edge. Start a fresh service for
each traced run. Use the [native collector build](../../../../benchmarks/decoder_panel/q4-speed/)
with CUDA 13. Set CUDA_INJECTION64_PATH to the collector library,
MUXRT_TRACE_DIR to a new private directory and MUXRT_TRACE_GRAPHS=1
in the traced service environment. Leave memory and API tracing off.
Stop the service after each schedule to flush records.

```sh
bash probe.sh "$PORT" "$PANEL" prefix > prefix.jsonl
bash probe.sh "$PORT" "$PANEL" edge > edge.jsonl
c++ clock.cpp -o "$TMP/clock"
TRACE_CLOCK="$TMP/clock" bash probe.sh "$PORT" "$PANEL" edge > trace.jsonl 3>windows.txt
# Restart with a new trace directory before the short schedule.
TRACE_CLOCK="$TMP/clock" bash probe.sh "$PORT" "$PANEL" short > short.jsonl 3>short-windows.txt
bash native.sh "$HOST" "$DEPLOYMENT" "$PANEL" > native.jsonl
```

The equivalent prefix and edge request generators were consolidated
into inputs.jq after capture. Run in a disposable copy to preserve the
archived windows. Run `bash check.sh` in the original directory for
offline validation, including rejection of a missing observation.
