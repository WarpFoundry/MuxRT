# BF16 output precision on Qwen3-4B

## Device kernel

The CUDA device helper at 4246d908 adds an optional third template
argument to `bf16_paged_prefill`. Set it only for finite query values
already rounded to BF16. In corrected mode the omitted query residual
is zero, while the unnormalized softmax probabilities still use two
terms. The default template behavior stays unchanged. The standard
dense worker continues using its FP32 KV pool.

[CUDA event measurements](attention.csv) on a single RTX 5060 Ti
used 32 query heads, eight KV heads, 128 features per head, reversed
16-token pages and BF16 inputs. Each variant ran ten warmups and 200
timed calls. The shorter path won at all 11 lengths. All output bytes
matched. The native page test also compares 64- and 128-wide queries
against FP64 on partial and offset pages with poisoned unused entries.

## Numerical experiments

The following builds are separate from the release. They use the
[rc20-based single-term BF16 worker](../bf16-gate/README.md) with the
original BF16 checkpoint and BF16 KV. The [previous experiment](../bf16-rounding/README.md)
rounded projection results and several other intermediate values.
Each patch is relative to the preceding align step except align itself.

* **align** rounds rotary coefficients and final vocabulary scores to BF16.
* **matched** also rounds the residual sum before normalization and SiLU
  before multiplication. This tests standalone CUDA operator behavior.
* **graph** instead keeps the attention residual in FP32 through
  the MLP addition, and normalized Q/K through rotation. It uses one
  term for the already rounded query and one for probabilities.
* **probability** keeps graph's query path and restores a second term
  for the probabilities. Its isolated historical patch is equivalent
  to the new rounded-query mode for these inputs.

The [synthetic probe](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/agent-mix/bf16-output/probe.py) calls vLLM 0.35.0 standalone operators
with seed 74832. Counts in [probe.json](probe.json) are differing
elements relative to each candidate. Rounding the residual before
normalization reduced differences from 131879 to 1 at width 2560.
Rounding SiLU before multiplying reduced them from 685189 to zero.
The benchmark's actual compiled graph can fuse operations. The local
vLLM run used native IR for RMSNorm and rotary embedding. Its generated
Inductor kernels fused Q/K normalization with rotation, SiLU with the
up product and residual additions with normalization. These boundaries
motivated the graph experiment. Exact arithmetic equivalence to that
graph has not been established.

## First-token scores

Each column covers 384 MMLU-Pro questions with invalid tokens counted
as misses. A and B are disjoint sets with two formats each. All four
panels were used for development. The last column counts first-token
disagreements across all 1536 responses, including invalid responses.

| Worker | A plain | A prefixed | B plain | B prefixed | Different from vLLM |
|---|---:|---:|---:|---:|---:|
| vLLM 0.35.0 | 138 | 168 | 155 | 181 | 0 |
| Earlier rounded | 136 | 166 | 153 | 181 | 29 |
| align | 136 | 168 | 155 | 181 | 19 |
| matched | 137 | 168 | 157 | 180 | 18 |
| graph | 138 | 169 | 155 | 179 | 14 |
| probability | 135 | 168 | 155 | 179 | 18 |

None passed every accuracy floor. The graph run produced 111, 0,
101 and 1 invalid responses respectively. The panel jobs supplied
predictions only. Their recorded latencies are excluded from comparisons.

## Generation timing

On the same card the graph worker took 33.855 ms to first token,
4225.80 prompt tok/s, 50.32 decode tok/s and 49.73 client output
tok/s. These are medians of three passes over the 16 fixed prompts,
one outstanding request, 64 greedy tokens, two 1024-token slots and
no prefix reuse. Each sequence repeated exactly across passes. The
first token also matched its separate one-token request.

The [earlier vLLM run](../bf16-gate/README.md) reached 4174.44
prompt tok/s, 48.62 decode tok/s and 48.10 client output tok/s.
The runs were separated in time and the engines time different
boundaries. The 1.23% internal prompt lead needs a paired client
comparison. The accuracy deficit independently excludes this build
from release.

## Replay

From the repository root with CUDA 13 and the toolchain and panel
inputs in the [gate replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/agent-mix/bf16-gate/replay.sh), set OUT to an
empty absolute output directory, PANELS to the directory containing
the four question files, BIN20 to the rc20 executable, BF16 to the
original Qwen3-4B checkpoint and VLLM_PYTHON to the vLLM interpreter.
Use Python with numpy and tokenizers for the native bench. Run

```sh
bash replays/evidence/agent-mix/bf16-output/replay.sh
```

To audit the archived runs with the sibling reference directories, run

```sh
python3 replays/benchmarks/native_stock/check_output_precision.py replays/evidence/agent-mix/bf16-output
```

The checker validates the worker identities across phase and panel
runs, scores the stored predictions and reports pass flags. A successful
audit can report failed accuracy gates.
