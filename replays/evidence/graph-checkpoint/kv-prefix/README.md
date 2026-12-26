# Sharing a 384-token prefix on one GPU

On an RTX 5060 Ti (16 GiB, driver 595.112.07), a repeated document prefix
saved 7.52 ms of median prefill on Qwen3-0.6B and 52.52 ms on Qwen3-4B.
An explicit lookup that missed cost 0.79 ms and 5.97 ms respectively.
Keep this feature off for unrelated prompts.

| BF16 checkpoint | Request | Median prefill (ms) | Median elapsed (ms) |
|---|---|---:|---:|
| Qwen3-0.6B | Ordinary | 12.14 | 31.98 |
| Qwen3-0.6B | Hit | 4.62 | 24.44 |
| Qwen3-0.6B | Miss | 12.93 | 32.78 |
| Qwen3-4B | Ordinary | 79.45 | 199.20 |
| Qwen3-4B | Hit | 26.94 | 146.62 |
| Qwen3-4B | Miss | 85.42 | 205.20 |

Each row summarizes 12 single-request samples in [results.jsonl](results.jsonl).
Within one warm MuxRT worker per model, the replay alternates the order of
the three modes and switches between two suffixes. Each prompt contains
512 synthetic token IDs and generates eight greedy tokens. Ordinary requests
skip cache access. A hit runs just the last 128 input tokens. A read in a
different scope forces a miss and splits prefill into 384 and 128 tokens.
The miss time includes that split. Prefill sums the traced prefill steps.
Elapsed time comes from the worker response.

## Reproduce

Set HOST to the absolute path of a built muxrt executable with matching
dense CUDA workers. Run from the repository root with Bash and jq.

```bash
for size in 0.6 4; do
  bash replays/benchmarks/decoder_panel/kv-prefix.sh "$HOST" "$HOME/models/Qwen3-${size}B"
done
```

The [replay](../../../benchmarks/decoder_panel/kv-prefix.sh) uses one cache
entry, two sessions and a 1,024-token context. All checks passed on both
models, including changed IDs, isolated scopes, concurrent readers, entry
replacement and eviction when two long prompts fill the pool. Each run
generated 386 positions across 50 requests including controls. Repeated
outputs matched their controls. This checks token consistency within MuxRT.
It provides no task accuracy score or comparison against another engine.

The [Hyperflare cache design](https://github.com/NVIDIA/hyperflare-inference/blob/22853e7540442a10958619f8ce3394e18d464ea2/helios/src/cache.rs#L202-L238)
inspired immutable checkpoints and reclamation. MuxRT shares committed
whole pages by reference in one worker and uses LRU eviction. It skips
pinned entries under memory pressure. Value-based eviction and host
offload are outside this experiment. See the [request contract](../../../../docs/interfaces.md)
for trust boundaries and deployment limits.
