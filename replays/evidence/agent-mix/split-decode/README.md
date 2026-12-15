# Single-token split attention on RTX 5060 Ti

The dense CUDA plugin at `1a3ab71d` reuses the projection scratch for
eight partial attention results per head. Each block handles four
query heads and one 128-token segment of the paged BF16 cache. The
last active segment also appends the incoming K/V pair. The output
kernel combines segment normalizers in a fixed tree, then accumulates
values in chronological order. This changes neither cache capacity
nor the model files. Multiple simultaneous rows retain their prior path.

## Evidence

The isolated CUDA comparison tested every length 1 through 1024 with
random page permutations and a poisoned last cache entry. All 4,194,304
BF16 values matched vLLM 0.35.0 FlashAttention 2 under the 1024-position
CUDA graph limit. The eager length-dependent configuration can select
different partitions. The native fixture separately checks cache writes,
invalid workspace sizes and 12 boundary positions against double precision.

The [local NVFP4 fixture](../local-nvfp4/README.md) and vLLM settings
are unchanged. The paired vLLM timings and 32 vLLM sequences are reused
from that comparison. MuxRT ran two new paired trials under the rc29 CLI
with the new worker. These are client estimates for one request at a time.
Both engines reran all eight question panels.

| Engine | Prompt tok/s | Decode tok/s | Exact answers |
|---|---:|---:|---:|
| MuxRT | 10179.94 | 116.97 | 24/32 |
| vLLM | 9396.30 | 115.61 | 24/32 |

All 16 timed continuations and all 32 short-task continuations agreed
through token 64. Both clients returned identical first tokens on 3072
requests covering 1536 distinct MMLU-Pro questions in two formats.
The plain format scored 527/1536 on FP4 and 568/1536 on BF16. With
an answer prefix the scores were 627/1536 and 672/1536. This preserves
the gap between the two artifacts. No claims about unseen weights,
other devices or concurrent throughput follow from this test.

## Checks

Run the following from the repository root with the local NVFP4 fixture.
The replay script documents all model and panel inputs.

```sh
z=replays/evidence/agent-mix/split-decode
python3 -m tests.plugins.native_paged_attention
python3 replays/benchmarks/native_stock/check_split_decode.py "$z" "$MODEL" extensions/dense-cuda/qk-norm/plugin.json
bash "$z/replay.sh"
```
