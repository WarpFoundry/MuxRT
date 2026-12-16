# BF16 layout selection across storage profiles

The host compares package-declared layouts within a common pool budget.
The checkpoints exercise two packages on one RTX 5060 Ti 16 GB. Both
use the native worker from 1956f8c2 with CUTLASS and FlashInfer headers.
Only the installed descriptors enable `bf16_prefill_cache`. The first
round used the development build of 5abe4f2a before the final pool
shortfall and overflow guards. The second used the final release build.

From the repository root, use a fresh import for each model. Set BIN to
the release binary alongside the configured plugins. Use the same Python
environment as the native streaming replay.

```sh
export MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
runner=replays/benchmarks/native_stock/profile_layouts.py
python "$runner" "$BIN" "$HOME/models/Qwen3-0.6B" extensions/dense-cuda/qk-norm/plugin.json 4096
python "$runner" "$BIN" "$HOME/models/SmolLM2-1.7B-Instruct" extensions/dense-cuda/plain/plugin.json 6144
```

Each round calibrates a four-request burst from seed 93624173, once for
64 output tokens and once for one. It freezes each resolution before
the next cache update. Each service warms up on the first holdout group,
then alternates one and 64 output tokens across eight groups of four
from seed 94724631. The short-output plan runs first. Times below are
median client completion times for the entire burst. Peak memory uses
20 ms process samples across both lengths. The compressed files group
the two runs of the script under `rounds` and include the timing reports,
output digests and individual burst durations.

| Model | Round | Tuned output | Profile and layout | 1 token ms | 64 tokens ms | Peak MiB |
|---|---:|---:|---|---:|---:|---:|
| Qwen3 | 1 | 1 | resident row-cache-28 | 6.019 | 208.003 | 2542 |
| Qwen3 | 1 | 64 | single-copy prefill-attention-28 | 7.404 | 202.096 | 2062 |
| Qwen3 | 2 | 1 | resident row-cache-28 | 6.188 | 209.027 | 2542 |
| Qwen3 | 2 | 64 | single-copy prefill-attention-28 | 7.406 | 206.394 | 2062 |
| SmolLM2 | 1 | 1 | resident base | 21.979 | 609.099 | 4462 |
| SmolLM2 | 1 | 64 | single-copy prefill-attention-24 | 27.891 | 505.818 | 4558 |
| SmolLM2 | 2 | 1 | resident row-cache-15 | 22.469 | 542.596 | 5902 |
| SmolLM2 | 2 | 64 | single-copy prefill-attention-24 | 27.720 | 502.337 | 4558 |

All output digests matched across layouts and rounds within each model.
The short SmolLM2 calibration changed its row-cache choice. In round one
the two resident choices differed by just 43 microseconds. Both rounds
selected the same storage profiles for each workload. No plan won both
lengths. This checks workload-specific resolution with total completion
as the objective. It does not establish isolated phase gains, general
accuracy, a benefit over bare single-copy or an external benchmark win.
