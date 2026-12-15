# BF16 attention grid order

The CUDA helper accepts the active device's SM count as an optional
last argument after the stream. The caller can pass the value captured
by LaunchProfile during initialization. For a causal grid with more
blocks than SMs, the alternate mapping puts the longest query tiles
at the lowest block indices and groups heads of the same tile on x.
The arithmetic within a block stays unchanged. Actual dispatch order
is hardware dependent. Small grids, grids exceeding the y dimension
limit and calls without a device profile keep the old mapping.

On an RTX 5060 Ti with 36 SMs, [the paired kernel benchmark](order.csv)
compared 65 pairs with the same BF16 KV and query data per pair.
All outputs matched bitwise. Of 47 eligible shapes all 47 improved.
The median old/new time ratio on those shapes was 1.158. The other
18 cases run the same kernel twice. Each timing averages 200 launches
after ten warmups. Inputs use reversed physical pages. The separate
native page fixture exercises nonzero offsets and poisoned KV tails.
These are device kernel results only. The default FP32 KV decoder
does not call this helper.

Run from the repository root with CUDA 13.

```sh
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 --default-stream per-thread -O3 \
  -arch=compute_80 -code=compute_80 -Isrc/plugins/devices/cuda/native/include \
  replays/evidence/agent-mix/attention-span/order.cu -o /tmp/muxrt-bf16-grid
/tmp/muxrt-bf16-grid
```
