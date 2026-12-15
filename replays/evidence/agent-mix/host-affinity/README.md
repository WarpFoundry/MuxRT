# CPU locality during short CUDA service turns

Tested host change 7f82f16a on a Core Ultra 7 265K with an RTX 5060 Ti
16 GiB. The rc28 Linux archive SHA-256 was
`ff9463b307abd4bddecafabe3bf1d6e67d2943a4617da3c94c008311a2bbf3ca`.
Both modes used the same native worker and BF16 model files. The launcher
could use CPUs 0 through 19. The compact service ran on CPU 3.

| Qwen3 | CPU mode | Prompt tok/s | Decode tok/s | Client output tok/s | P50 / P90 / P99 inter-token gap (ms) |
|---|---|---:|---:|---:|---:|
| 0.6B | inherit | 12962.10 | 279.41 | 269.28 | 3.595 / 3.722 / 3.819 |
| 0.6B | compact | 13732.45 | 314.22 | 302.99 | 3.137 / 3.174 / 4.978 |
| 4B | inherit | 2479.95 | 50.52 | 49.01 | 19.798 / 19.934 / 20.042 |
| 4B | compact | 2504.31 | 51.47 | 49.94 | 19.334 / 19.386 / 22.872 |

Each pass sent 16 fixed prompts one at a time after warmup, generating
64 greedy tokens each. Prompt rate includes the first output token's
latency. Decode uses the next 63 intervals. Client throughput includes
the whole request. Rates are medians over passes. Percentiles use the
nearest rank across 4,032 intervals per mode for 0.6B and 3,024 for 4B.
The smaller model ran two passes per process in inherit, compact, compact,
inherit order. The larger ran three passes per process, compact first,
so temporal drift may affect the small 4B gain.

Compact placement saved about 0.46 ms per median token on both models.
P99 rose by 30.35% and 14.12% respectively. Keep this option off by
default. These are within-engine comparisons. The [earlier vLLM
measurements](../cuda-policy/README.md) still show a substantial prompt
throughput gap on both models.

All 224 timed completions matched the corresponding rc27 token IDs.
The additional 4B boundary test matched rc27 on 16 input lengths from
16 to 1,008 tokens in both single and queued execution. This checks
output stability on the fixture. Wider task accuracy remains unverified
for this build.

From the repository root, audit the archived runs with

```sh
python3 replays/benchmarks/native_stock/check_placement.py replays/evidence/agent-mix/host-affinity
```

To collect fresh data, set BIN27 and BIN28 to the release executables
and SMALL and FLAGSHIP to the two local model directories. Run
`bash /path/to/host-affinity/replay.sh` in an empty directory using
absolute paths. The script emits uncompressed JSON. The archive checker
expects gzip files alongside the sibling cuda-policy reference directory.
