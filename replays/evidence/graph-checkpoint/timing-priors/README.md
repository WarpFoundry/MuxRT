# Reusing timing estimates across processes · 26 December 2026

MuxRT implements its own version of the [Hyperflare cost cache idea](https://github.com/NVIDIA/hyperflare-inference/blob/22853e7540442a10958619f8ce3394e18d464ea2/helios/src/server/runtime/cost_cache.rs).
The scheduler can use a recent measurement for the first matching dispatch
after restart. The default remains off.

Run from the repository root with a native release host built with
`scheduler,decoder-chat`, matching hybrid CUDA plugins, Bash and jq.

```sh
bash replays/benchmarks/decoder_panel/timing-priors.sh \
  /path/to/bin/muxrt ~/models/Qwen3.5-{0.8,2,4}B
```

Each BF16 checkpoint runs in three separate processes on an RTX 5060 Ti
16 GiB (595.112.07). Each process receives the same [30 prompts](../hyperflare-baseline/samples.json)
with one session and four greedy tokens per prompt. The first writes a fresh
record, the second restores it and the third disables the cache.

In [results.jsonl](results.jsonl), the two arrays compare the median of
the last five measured durations to the first restored forecast in ms.
Columns are 16, 128 and 512 input tokens, then one decode step.
The initial cold worker launch is excluded from the 16-token history.
The script also checks that each first valid measurement takes over,
that disabled and cold estimates start empty, and that token IDs match
across all three runs. Counts refer to unique output positions per model.

These measurements test restart behavior. They do not establish a speedup,
concurrent scheduling benefit or task accuracy against a reference engine.

A separate 0.8B check held stdin open during two three-second gaps after
requests 15 and 22. A record existed before EOF. Replacing it with truncated
JSON resulted in an empty first decode forecast and a new four-row record.
Setting `MUXRT_CUDA_GRAPH_TRANSFERS=1` produced a second scope and an empty
first decode forecast. All three runs agreed on generated IDs.
