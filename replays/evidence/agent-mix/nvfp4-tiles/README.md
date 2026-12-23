# SM120 NVFP4 decode tiles on RTX 5060 Ti 16 GB

The e307b132 CUDA plugin keeps the original Qwen3-4B NVFP4 checkpoint
and adds an optional second layout of QKV and gate/up matrices. The
[implementation notes](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/extensions/dense-cuda/README.md#optional-nvfp4-projection-layouts)
describe the format. The base reservation is 4,462 MiB. The full layout
reserves 5,728 MiB (+1,266 MiB). With BF16 resident the resolver selected
only QKV at 4,766 MiB alongside the 9,997 MiB BF16 layout. All plans have
a separate 16 MiB work grant. Alternating requests matched the isolated
outputs. Budget inspection runs before CUDA initialization.

## Matched NVFP4 comparisons

The native runs used the rc39 host with the new worker for three trials
per profile. Archived vLLM 0.35.0 FlashInfer controls used the same GPU,
checkpoint file hashes, token IDs, BF16 KV and 16-token pages. Timing
requests use 64 forced greedy tokens without speculative decoding, prefix
reuse or pruning. The [chat](../recipe-pairs/README.md) and
[single](../long-prefill/README.md) controls use 288 MiB KV.
The [mixed](../length-pairs/README.md) control reserves one additional
null block to provide all 128 writable pages. The single reference
has two trials, the two paired controls have three.

| Profile | Native prefill | vLLM prefill | Gain | Native decode | vLLM decode | Gain |
|---|---:|---:|---:|---:|---:|---:|
| Single | 19372.10 | 16215.84 | 19.46% | 125.61 | 113.94 | 10.23% |
| Paired chat | 19041.36 | 15025.55 | 26.73% | 251.48 | 229.38 | 9.64% |
| Paired mixed | 22884.60 | 21197.18 | 7.96% | 244.35 | 223.03 | 9.56% |

All rates are median tokens/s. All measured continuations matched.
The NVFP4 quality panels matched each choice and each generated
sequence, with 132/384 and 24/32 correct on both engines. The
two-width CUDA fixture compared all output bits of QKV and gate/up
against cuBLASLt across 16 cases. This is a decode optimization.
Differences in prefill include earlier work.

## Sustained generation

The [previous worker](../nvfp4-attention/README.md) and the new worker
ran in separate warm services on the same GPU. Both stayed resident.
Within each width, eight prompt groups ran in alternating order, one
service at a time. Each output has 512 tokens. Rates divide aggregate
decode tokens by elapsed time after the first token.

| Width | Previous tokens/s | New tokens/s | Gain | Faster groups |
|---|---:|---:|---:|---:|
| Single | 120.19 | 126.04 | 4.87% | 8/8 |
| Paired | 235.50 | 247.35 | 5.03% | 8/8 |

All 12,288 output tokens matched between workers. Each width was
warmed separately. These numbers exclude loading and tile preparation.

## Package and fallback

The local Linux rc40 archive SHA-256 was
`8d057304c87f31ada0720ac3a5e1ee884ed67a63b4daaba1fd9491c2132ebb67`.
The dense worker matched the benchmark binary after normalizing the
compiler temporary file ID. The release smoke test passed and both
checkpoints answered a simple arithmetic prompt correctly.

A separate local capacity test held temporary allocations during
resolution and released them before execution. At 4,709, 5,639 and
7,339 MiB free the host selected base, QKV and full layouts respectively.
The frozen plans produced identical 16-token continuations for the same
two requests as the isolated NVFP4 test. This checks selection under
pressure and subsequent execution, not execution while memory is held.

## Reproduction

Use the local NVFP4 checkpoint, the same frozen plain choice panel
and the two worker installs on a free SM120 GPU.

```sh
python3 -m tests.plugins.native_paged_attention
python3 -m tests.plugins.native_pair_cache "$WORKER" "$BF" "$FP"
python3 -m tests.plugins.native_auto_layout "$MUXRT" "$BF" "$FP"
python3 replays/benchmarks/native_stock/decode_turns.py "$FP" "$PREVIOUS" "$MUXRT" turns.json
python replays/benchmarks/native_stock/check_fp4_tiles.py "$FP" plain.json
```
