# W8 projection, cache and attention precision

All tests use the same [RTX 5060 Ti](../tiles/device.txt), rc20 CLI,
[Qwen3-4B weights and labels](../channel/README.md), and one active
request without prefix reuse. Each worker runs the 16 one-token
requests and the 16 full 64-token generations in separate passes
before each quality panel. Times include JSON transport. The two timing
passes use identical inputs regardless of the later answer format.
The reference vLLM split pass took 33.79 ms and scored 136 plain
and 167 prefixed. Native BF16 scored 136 and 168. Both scores must
meet the stronger reference independently.

## Variants

* rc20 uses FP32 KV storage and corrects BF16 W8 projection inputs.
* kv changes only the KV pool and directly consumed current row to BF16.
* projection keeps FP32 KV and omits the low projection input term.
* both combines these changes. The [rc20 archive](../occupancy/README.md)
  supplies both this worker's results and the release control.
* rounded additionally rounds intermediate activations, residuals and
  logits to BF16 at operation boundaries while retaining FP32 buffers.
* tile starts from both and uses a 16-query Tensor Core attention tile
  with a paged BF16 KV pool for contiguous turns. Decode is unchanged.
* corrected adds a second BF16 term for queries and softmax weights
  inside that attention tile. W8 projections still use one term.

## Results

| Worker | First token ms, two runs | Max sampled MiB | Plain /384 | Prefixed /384 |
| --- | --- | ---: | ---: | ---: |
| rc20 | 60.67, 60.88 | 5124 | 135 | 168 |
| kv | 60.42, 60.89 | 4836 | 135 | 167 |
| projection | 37.72, 38.32 | 5124 | 135 | 168 |
| both | 37.95, 37.92 | 4836 | 135 | 168 |
| rounded | 38.06, 37.92 | 4836 | 133 | 168 |
| tile | 34.55, 34.39 | 4836 | 134 | 167 |
| corrected | 34.42, 34.94 | 4836 | 135 | 167 |

Most of the measured time reduction came from using a single term
for W8 projection inputs. BF16 KV storage saved 288 MiB. The attention
tile saved another 3–4 ms. Even the fastest measured pass trailed
the vLLM first-token reference. No worker met both accuracy floors.
The [summary](summary.json) lists changes to 64-token sequences and
invalid answer counts. The estimated decode rate subtracts independent
requests and cannot establish a matched phase win.

## Reproduction

Use the [shared panel setup](../channel/README.md). Set BIN20 to the
absolute rc20 executable and W8 to the shared checkpoint. From the
repository root run `bash replays/evidence/agent-mix/precision/replay.sh`
with CUDA 13 and the plugin build prerequisites. The script reconstructs
standalone workers from 80eb3587 in temporary trees. Its source patches
are confined to the dense plugin build. The release stays unchanged.

The CPU-only audit is
`python3 replays/benchmarks/native_stock/check_w8_arithmetic.py replays/evidence/agent-mix/precision`.
The CUDA test `python3 -m tests.plugins.native_paged_attention` checks
the current templated implementation against FP64 CPU and FP32 CUDA
references, including partial pages, masked NaNs and long prefixes.
