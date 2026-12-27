# Restoring evicted KV prefixes from host memory

On an RTX 5060 Ti (16 GiB), host snapshots saved 933 ms across 42 requests
on Qwen3-4B. Qwen3-0.6B took 6 ms longer overall. Its repeated reads got
faster, but saving new documents during the scan erased that gain. Host
retention is opt-in. Size it for a repeated working set and include the cost
of writing snapshots when deciding whether to enable it.

| BF16 checkpoint | Phase | Requests | Host restores | GPU only (ms) | GPU + host (ms) |
|---|---|---:|---:|---:|---:|
| Qwen3-0.6B | Repeat | 22 | 16 | 466.39 | 389.47 |
| | Shift | 12 | 0 | 176.83 | 184.84 |
| | Scan | 8 | 4 | 173.14 | 247.82 |
| | Total | 42 | 20 | 816.36 | 822.13 |
| Qwen3-4B | Repeat | 22 | 16 | 2856.63 | 2012.69 |
| | Shift | 12 | 0 | 1070.07 | 1070.07 |
| | Scan | 8 | 4 | 1101.00 | 1011.51 |
| | Total | 42 | 20 | 5027.70 | 4094.27 |

[Raw results](results.jsonl) sum request elapsed times from submission,
including transfer and generation. Each model runs once per configuration
in a fresh worker, GPU only first. Small differences can reflect noise.
Both workers use two GPU entries with LRU replacement and the same
[three request phases](../kv-policy/). Only the second adds a 512 MiB
host tier. Its peak snapshot payload reached 378 MiB and 486 MiB,
respectively. Both models had 13 GPU hits per configuration. Each host
restore avoided another 384 tokens of prefill. All four greedy tokens per
request matched the corresponding uncached control. The nine control
requests per worker are excluded from the table. This checks consistency
within MuxRT on synthetic inputs. It does not establish task accuracy
or speed relative to Hyperflare.

## Reproduce

Set HOST to an absolute path to muxrt with matching dense CUDA workers.
Run from the repository root with Bash and jq.

```bash
for size in 0.6 4; do
  bash replays/benchmarks/decoder_panel/kv-policy.sh "$HOST" "$HOME/models/Qwen3-${size}B" host
  bash replays/benchmarks/decoder_panel/kv-prefix.sh "$HOST" "$HOME/models/Qwen3-${size}B" host
done
```

The [pressure replay](pressure.jsonl) uses one GPU slot and 64 MiB of
host memory. It checks restoration after capacity replacement and after
two simultaneous 1,024-token requests consume all device pages. Each
worker processed 50 requests including concurrent readers and controls.

[Hyperflare checkpoint demotion and promotion](https://github.com/NVIDIA/hyperflare-inference/blob/22853e7540442a10958619f8ce3394e18d464ea2/helios/src/cache.rs#L922-L969)
inspired the two tiers. MuxRT copies complete immutable K/V pages into
bounded pinned buffers. It groups contiguous physical pages, queues copies
on the worker stream and waits before publishing or reusing the pages.
No overlap with subsequent requests is assumed. This path needs free GPU
pages for a restore and has no disk tier or cross-worker sharing.
See the [configuration and trust boundary](../../../../docs/interfaces.md).
