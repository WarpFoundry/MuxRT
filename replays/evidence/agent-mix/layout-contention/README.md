# Two BF16 models sharing one CUDA memory pool

The host at 5085546e uses opaque resident layout IDs, live availability
and calibration reports. The dense CUDA package still owns the layout
implementations and declares the SM120 requirement. No model names,
layer counts or architecture checks entered the host.

On one RTX 5060 Ti 16 GiB we used the two-session projection-preview
worker for Qwen3-4B and Qwen3-0.6B. Each calibration used a batch of
two four-token prompts and 32 generated tokens per request. It checked
exact output equality across one warmup and five measured passes per
layout. We held a separate CUDA allocation to leave about 12500 MiB
free during resolution and execution. Both base grants fit. The
first upgrades (1296 and 636 MiB) each fit individually and exceed
the available surplus together.

In the [initial replay](first.json) the median batch savings were
26112 and 18714 microseconds respectively. Ranking by time saved per
MiB would favor the smaller model and leave too little space for
the larger upgrade. The calibrated planner chose the larger absolute
saving with either declaration order. Without calibration the first
declared model (0.6B) received the upgrade.

A [clean replay](recheck.json) with the final release build measured
28555 and 27521 microseconds saved. The same three layout choices and
token sequences were reproduced. The narrow difference on the second
run illustrates sensitivity to timing noise.

Each service executed alternating batches on the two models twice,
with 16 generated tokens per request. All 128 token positions per
service matched across the three configurations. The check covers
layout selection and output stability. The savings are isolated
calibration measurements. They do not measure joint service latency,
relative demand, accuracy on other prompts or gains over vLLM.

## Reproduction

Use a free 16 GiB SM120 card with libcudart.so.13 on the library path,
the two-session worker, and the rebuilt scheduler-enabled CLI. The
fixture uses an isolated temporary cache. The script computes the
expected winner from new measurements and fails if either first
upgrade no longer improves its calibration workload.

```sh
python tests/plugins/native_layout_contention.py "$CLI" "$BF" "$SMALL"
cargo test --offline -p muxrt-host --lib deployment::residency
```
