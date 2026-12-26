# Which prefix should stay in GPU memory?

A two-entry cache can lose a frequently used prefix when two other documents
arrive between reads. The optional `cost` policy retained that prefix on
both checkpoints. The tradeoff was slower adaptation to new documents.

| BF16 model | Phase | Requests | LRU hits | Cost hits | LRU prefill (ms) | Cost prefill (ms) |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | Repeat | 22 | 3 | 9 | 259.77 | 209.86 |
| | Shift | 12 | 10 | 7 | 77.03 | 97.27 |
| | Scan | 8 | 0 | 0 | 103.59 | 104.35 |
| | Total | 42 | 13 | 16 | 440.39 | 411.48 |
| Qwen3-4B | Repeat | 22 | 3 | 9 | 1704.59 | 1354.86 |
| | Shift | 12 | 10 | 8 | 440.11 | 563.88 |
| | Scan | 8 | 0 | 0 | 686.71 | 685.92 |
| | Total | 42 | 13 | 17 | 2831.41 | 2604.66 |

These are sums of traced prefill times on one RTX 5060 Ti (16 GiB).
Including decode, summed request times went from 811.63 to 783.10 ms
and from 5013.48 to 4775.79 ms. Each policy ran once in a fresh worker,
LRU first. Treat small differences as noisy. This tests retention in MuxRT
under a synthetic sequence. It does not measure Hyperflare performance.

## Replay

Set HOST to the absolute path of a matching muxrt build with dense CUDA
workers. Run from the repository root with Bash and jq.

```bash
for size in 0.6 4; do
  bash replays/benchmarks/decoder_panel/kv-policy.sh "$HOST" "$HOME/models/Qwen3-${size}B"
done
```

The [script](../../../benchmarks/decoder_panel/kv-policy.sh) starts with
nine uncached controls per worker. Every request generates four greedy
tokens from 512 input IDs. Both policies matched the corresponding control
tokens for every request. Each hit reuses 384 tokens. The repeat phase
uses A four times then cycles B, C, A six times. Shift alternates D and E.
Scan cycles through four other documents twice. Cache contents carry over
between phases. [Raw samples](results.jsonl) exclude controls.

## Policy

[Hyperflare's GDSF priority](https://github.com/NVIDIA/hyperflare-inference/blob/22853e7540442a10958619f8ce3394e18d464ea2/helios/src/cache.rs#L455-L493)
inspired an independent policy for MuxRT's disjoint whole-page entries.
On publication, the worker divides prefix forward time by page count.
Batched forwards apportion wall time by pending tokens, an approximation.
Each promoting hit raises the multiplier by one up to four. Entry priority
is this weighted cost per page plus the eviction clock at publication or
last promotion. The clock tracks the highest evicted priority. Lowest
priority goes first, breaking ties by recency. This does not price host
restores or shared checkpoint trees. See [configuration](../../../../docs/interfaces.md).
