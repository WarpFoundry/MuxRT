# Full-window CUDA workspace reuse

The Qwen3-4B decoder on RTX 5060 Ti shares memory between operations
with disjoint lifetimes. The [previous worker](../README.md) reserved
272 MiB for the following activations, excluding two small K/V buffers
and the rotary table that are unchanged.

| Allocation | BF16 | NVFP4 |
|---|---:|---:|
| Live residual | 20 MiB | 20 MiB |
| Suspended residuals, two leases | 20 MiB | 20 MiB |
| Projection output and later vocabulary scores | 76 MiB | 76 MiB |
| Normalization, queries, attention and MLP | 38 MiB | 32 MiB |
| Decode queries, compact residual or projection probe | 76 KiB | 76 KiB |

Attention output starts 16 MiB into the shared workspace. Its source
and destination occupy disjoint ranges while the output projection
packs inputs. The BF16 MLP uses the full 38 MiB only after attention.
Saved continuations, terminal projection comparisons and the live
residual must survive these writes and have separate allocations.
The 288 MiB KV pool, context lengths, tile caches and GEMM workspaces
are unchanged.

## Device grants

Values are resident MiB, excluding the 16 MiB work allowance per
instance. The adapter rounds the entire allocation to MiB. Isolated
runs retain the 36-layer gate cache and combined QKV and gate tiles.
The shared run retains the 18-layer gate cache and QKV tiles.

| Precision | Previous isolated | Current isolated | Previous shared | Current shared |
|---|---:|---:|---:|---:|
| BF16 | 11278 | 11160 | 9982 | 9864 |
| NVFP4 | 5712 | 5589 | 4751 | 4627 |

## Service checks

The paired pause test starts two 1,024-token prompts, suspends after
four layers, restores both rows and checks sampled top-1 results against
uninterrupted greedy execution. The boundary replay uses the default
descriptor for both checkpoints. It checks 14 single and paired sizes
seven times per worker, from one decode row through 2,048 total tokens.
The alternating co-residency test checks each pair against isolated
execution. The fallback Qwen3-0.6B and SmolLM2-135M inspection outputs
were byte-identical to those of the previous build.

For staggered timing and quality we use the same [reduction settings
and vLLM controls](../../sum/bfproj/deployed/README.md) as the previous
build. BF16 has full reductions and NVFP4 uses its standard configuration.
All 20 timing streams and all 256 quality streams match the previous
worker. The 960-token arrival overlaps generation. Incoming rate includes
scheduling through its first token and ongoing rate includes contention.

| Precision | Engine | Incoming tokens/s | Ongoing tokens/s |
|---|---|---:|---:|
| BF16 | vLLM 0.35.0 | 4654.39 | 42.19 |
| BF16 | MuxRT | 5145.08 | 47.80 |
| NVFP4 | vLLM 0.35.0 | 16718.04 | 106.32 |
| NVFP4 | MuxRT | 19478.54 | 118.23 |

These runs check throughput against matched archived vLLM baselines.
They do not establish a speedup over the previous MuxRT build.
The NVFP4 retention check still fails on six distinct items.

## Reproduction

Use the parent replay to install both descriptors and run the grouped,
co-resident and staggered tests. PREVIOUS and CURRENT are CLI binaries
with the default plugins in the corresponding installations.

```sh
T=replays/benchmarks/native_stock
python3 -m tests.plugins.native_pair_cache "$work/base/plugins/qk-norm/worker" "$BF" "$FP"
python3 -m tests.plugins.native_auto_layout "$CURRENT" "$BF" "$FP"
python3 -m tests.plugins.native_grouped "$CURRENT" "$BF"
python3 "$T/check_window_workspace.py" bf16 "$BF" --capture "$PREVIOUS" "$CURRENT" "$work/bf16-boundaries.json"
python3 "$T/check_window_workspace.py" nvfp4 "$FP" --capture "$PREVIOUS" "$CURRENT" "$work/nvfp4-boundaries.json"
python3 "$T/check_window_workspace.py" bf16 "$BF"
python3 "$T/check_window_workspace.py" nvfp4 "$FP"
```

The last two commands audit the committed receipts. The NVFP4 command
returns nonzero after checking the archived per-item controls.
