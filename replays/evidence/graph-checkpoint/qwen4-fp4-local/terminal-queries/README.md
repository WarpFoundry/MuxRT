# Query only the requested final position

Each full-attention layer still appends every key and value. The final
layer can stop after this append for a span with no requested output.
For the span containing the requested position it reuses the rounded
input from the KV projection, computes one query at its original absolute
position and writes the result at its original row. Earlier layers still
produce all rows. The one-token decode path retains its joint dispatch.

## Local comparison

RTX 5060 Ti, SM120a, original Qwen4 FP4-Local shards, W4A16 experts,
E4M3 KV and the [host input cache plan](../input-cache/inputs.json).
Each row is one fresh native process in execution order. Values are median
wall times in milliseconds through the first raw score row, including host
readback and writing to the digest pipe. Each length uses eight samples
after two warmups. A regression test compiled during the last control run.
Treat small timing changes as preliminary. This measures neither client
TTFT nor device-only prefill and cannot establish parity with Flare.

| Build | 16 tokens | 128 tokens | 512 tokens |
| --- | ---: | ---: | ---: |
| 70cb90c6 | 31.54 | 147.23 | 614.32 |
| Final query | 31.37 | 146.34 | 607.94 |
| Final query | 31.43 | 146.39 | 607.18 |
| 70cb90c6 | 31.60 | 147.68 | 620.59 |

Each process handled 30 timing requests plus eight four-token continuations
covering 1 to 512 input tokens and several chunk boundaries. The SHA-256
digest of all 62 rows of 248,320 FP32 scores was identical across builds
and process restarts. The fixed pool high water stayed at 14,892,503,200
bytes. No task accuracy was measured here.

Run `bash check.sh` to verify the request digest, compare recorded output
digests and summarize the logs. To regenerate on the same hardware, check
out this change, set CUDA_HOME and make nlohmann/json available to nvcc.
Run `bash replay.sh "$MODEL" "$LAYOUT" "$GPU_UUID"` here. From the repository
root run `bash extensions/mixed-moe/check-stream.sh --kv-e4m3 "$MODEL" "$LAYOUT"`
to compare a two-chunk prompt followed by decode against full recomputation.
