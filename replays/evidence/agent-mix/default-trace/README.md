# BF16 attention against default vLLM

The CUDA device plugin exposes an optional 128-key span for contiguous
turns with 128-wide heads, four query heads per warp group and 16-token
pages. The caller owns the page table and the appended KV pool.
The kernel normalizes in reverse span order and rescales the running
denominator before adding individual terms. A partially visible span
can have no visible keys for some rows. Its initial mass stays zero.
The page-at-a-time and corrected paths remain available.

The fixture in tests/fixtures/native_pages/bf16_prefill.cu compares
reversed physical pages to a CPU FP64 causal reference. The maximum
absolute error over four span cases was 0.001275. These include
a 19-token turn starting at position 121 with unused page slots
filled with NaNs.

On RTX 5060 Ti, vLLM 0.35.0 with Torch 2.14.0+cu130 reported default
BF16 reduced precision enabled. Capture used the same seeded 192 token
IDs as the [rotary experiment](../layer-trace/README.md). Both control
and capture produced token 220. Replaying the actual attention inputs
at each layer matched all 36 BF16 output arrays after rounding
(192 rows by 32 heads by 128 channels per layer). This isolates the
attention kernel and does not establish end-to-end accuracy.

Set absolute paths OUT, VLLM_PYTHON and BF16 and run the following
from the repository root. Use a new OUT directory. Intermediate tensors
stay local. The harness uses the benchmark-only GPU worker hook.

```sh
bash replays/evidence/agent-mix/default-trace/replay.sh
python3 -m tests.plugins.native_paged_attention
```
