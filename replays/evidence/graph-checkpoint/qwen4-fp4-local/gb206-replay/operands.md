# GB206 W4A16 operand audit

The independent Flare core carries unit input vectors for 30,720 routed
projections. The original scalar check still fails for all 30,720
reciprocals. All global weight multipliers matched after the packing
adjustment. The new check follows those vector addresses into the graph.

## Bindings

The [gather implementation](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/hyperflare_recipes/components/tiered_moe_kernel/csrc/demand_and_wait.cu#L1038-L1077)
copies four layer vectors into four distinct staging buffers. Argument
indices below start at zero. The audit decodes absolute addresses from
the local manifest and kernel blobs. It checks the same 40 ordered sets
of four consecutive 1 KiB initializers used in the [scale audit](../verify-scales.cpp).

| Vector | Gather source | Gather destination | Direct W4A16 fused arguments |
|---|---:|---:|---|
| Gate/up activation | 12 | 8 | None |
| Gate/up weight | 13 | 9 | 10, 15 |
| Down activation | 14 | 10 | None |
| Down weight | 15 | 11 | 11 |

Across the 19 graph records, all 715 gather/fused pairs have a chain of
dependency edges from gather to fused execution. The audit scans every
eight-byte window of kernel argument blobs for addresses in the layer
vectors and staging ranges. It rejects additional references, missing
dependencies or unexpected relocations. A local negative control replaced
argument 10 in a decoded copy with the activation staging address. The
check rejected it. No stored graph or model bytes were changed.

This narrows the scale discrepancy to vectors with no observed direct
arithmetic binding. Keep the original input check. Static addresses cannot
rule out pointer arithmetic, indirect accesses or different runtime
bindings. They also cannot establish rounding order, numerical parity or
repeatability. Changing MuxRT to multiply W4A16 inputs by calibration
reciprocals has no support from this evidence.

## Executed calls

[Captured kernel names](trace-operands.tsv) cover both the original
independent replay and the later [scatter-read comparison](../scattered-reads/).
All 30 measured Flare requests had 79 gathers, 79 fused calls and 79 sums
before the first output, followed by 600 of each across 15 decode intervals.
No packed A4 quantizer or A4 prefill GEMM appeared in these windows.
The trace cannot identify arguments or distinguish graphs with equal counts.

The [serialized records](graph-operands.json) for prefill128-no-mtp,
prefill256-no-mtp and terminal_prefill512-no-mtp show two calls for each
of layers 0–38 and one for layer 39. Nonterminal prefill512-no-mtp omits
the last layer's experts. Decode1 has one call per layer. MuxRT already
limits the [final residual](../../../../../extensions/mixed-moe/decoder.cuh)
to the requested row and skips that expert stage on nonterminal chunks.

For 512 input tokens in the second capture, five-run median prefill kernel
subtotals were 44.74 ms for gathers, 96.33 ms for fused computation and
2.17 ms for sums. These are separate medians, excluding waits and copies.
MuxRT's latest [internal trace](../expert-dispatch/) recorded 500.25 ms
across grouped and single expert projections and SwiGLU. These categories
have different boundaries. The comparison motivates batching multiple
expert matrices per launch while preserving the required activation and
accumulation semantics. It is insufficient for a release decision.

## Reproduce

Use the [same verified local core and compiler setup](../reference-repeat/weights.md).
The original `--gb206-native` output must still match graph-precision.json.
From this directory run the following commands.

```sh
set -eo pipefail
"$TMP/graph-precision" "$CORE/model.safetensors" \
    "$CORE/deployments/gb206-tp1-pool/rank-0/graphs.safetensors" --gb206-operands |
    cmp - graph-operands.json
bash check.sh
```

The TSV fields are capture, round, input length, phase, calls per kernel
family, gather nanoseconds, fused nanoseconds and sum nanoseconds.
The script checks both archived sets of GPU traces without a live GPU.
