# Native checkpoint plugins

The product discovers one directory per plugin in the installed `plugins/`
directory or in `MUXRT_MODEL_PLUGINS`. The directory name is opaque. The
distribution's optional `default.json` pins a set of file digests and named
download roots for `@default`. Local checkpoint discovery does not read it.

## Routed BF16 feed-forward layers

The `qk-moe` descriptor matches Qwen3-MoE checkpoints with standard RoPE,
normalized queries and keys, and BF16 weights. Import and run use the same
worker as the dense descriptors. The host sees ordinary generation steps.
The decoder uses BF16 paged KV, a 1024-token context, two sessions by default and
256-token prefill chunks. Use `--max-sessions 4` at import to provision four
independent sessions. For short turns with sufficient workspace,
one captured projection reads the vocabulary for all rows.
The graph emits a logits row and a greedy pick for every input row. A prompt
selects its last row while independent decode requests use distinct rows.
The decoder reuses the query buffer or projection scratch for these scores.
When four sessions are provisioned, the paged BF16 plan admits up to four
fresh prompts of 17–128 tokens each into a shared prefill. All fit the
existing 512-row workspace. The lower bound keeps scalar projections out of
tensor-core batches. Larger or mixed turns fall back to pairs or separate
requests. Each sequence retains its own page table. The decoder keeps all
last-layer rows until the final hidden state for each prompt is selected.
The upper bound can be lowered with `bf16_opening_limit`.

For decode-heavy experiments set `"bf16_pack_experts": true` in the installed
routed descriptor before import. This is off by default. Both projection
widths must be multiples of 256, otherwise the original BF16 path is used.
The CUDA worker packs each eligible block of 256 weights once after upload.
A sign and an 11-bit offset reproduce every BF16 bit. Blocks outside that
range stay raw. The index adds four device bytes per block and is included
in admission. Device slots retain their original size. This saves read
traffic on compressible weights, with no reduction in allocated weight
storage. Repeated unpacking can reduce prefill throughput. See the
[service measurements](../../replays/evidence/agent-mix/bf16-matrix/routed/README.md).

The decoder supports up to 256 experts with softmax top-k
and optional renormalization. The checkpoint controls `decoder_sparse_step`
and `mlp_only_layers`. No experts are offloaded. The full weight set and
workspace must fit on one GPU.

For each routed layer the loader accepts either per-expert BF16
`gate_proj.weight`, `up_proj.weight`, `down_proj.weight` or stacked
`experts.gate_up_proj` [E,2M,H] and `experts.down_proj` [E,H,M].
It checks the original shard index and byte ranges before splitting stacked
metadata into upload slices. The decoder reserves the route arrays and
expert scratch once from its fixed grant and reuses them across layers.
All-routed checkpoints omit the dense MLP buffers. The model package owns
routing policy and the residual addition. Projection and routing kernels
live in the CUDA device plugin.

Run `python extensions/dense-cuda/tests/routed.py /path/to/bin/muxrt`
with the installed descriptor and Transformers 5.25.1, PyTorch and
safetensors. The test uses local random weights and a test tokenizer. It
checks inspection failures, chunking, concurrent decode and generated token
IDs against Transformers. Production execution requires no Python.

Add `--audit-reload` to compare the same generations against a second
Transformers instance loaded from the exported files. This first verifies
the parameter values and dtypes. It reports differences in recreated
buffers and the first token mismatch on the common prefix, including
both scores. For strict token comparisons, a first-index tie still fails.
The four-token short replay retains its original maximal-score check.
See the [two-reference findings](../../replays/evidence/agent-mix/bf16-matrix/routed/README.md#checkpoint-reload-audit)
for known failures.

## Paged KV precision

For unquantized text checkpoints, the generic BF16 paged path can
compute a common causal prefix once for three or four fresh prompts
within the configured opening range. Each prompt retains a private
readout query. The batch must save at least 32 query rows. The KV append
kernel writes the shared projections into each request's own pages
before attention runs. This saves computation without reducing reserved
KV memory. There is no cache across batches. Media-conditioned embeddings
are excluded because identical token IDs can represent different inputs.

A paused follower saves its complete residual on the host so the first
request can be cancelled and its slot reused. Run
`python extensions/dense-cuda/tests/decode_handoff.py --prefill-only RESOLVED.json`
against a four-session deployment to check cancellation and reordered
restoration with the generic paged path.

Set `"kv_dtype": "BF16"` in the model plugin descriptor to use BF16
key and value pages on the generic packed decoder. The installed
`qk-moe` profile enables it. Generic packed plans default to FP32 for
two sessions. With four sessions the shipped dense descriptors
(`bf16_reduction=auto`) select BF16 pages for BF16 weights when no
full-window implementation matches. This also works without cuBLAS.
Projection accumulation and vocabulary scores stay FP32. Explicit FP32 KV
still rejects four sessions. Quantized weights and descriptors without
automatic reduction keep their previous selection rules.
Full-window plans always use BF16 and reject an explicit FP32 request.
Reimport the checkpoint after changing the descriptor.

To exercise generic dense inspection and live batch transitions with
SmolLM2-135M-Instruct, set SMALL to the local checkpoint directory.

```sh
python3 extensions/dense-cuda/tests/paged_policy.py "$root/plugins/plain" "$SMALL"
python3 extensions/dense-cuda/tests/four.py "$root" "$SMALL"
```

The generic BF16 plan carries `paged_kv_dtype` and `paged_kv_bytes`
through resolution. The worker checks both before loading weights. Its
load report exposes `kv_dtype` and `kv_bytes` across all decoder plans.
The byte count covers both K and V for all layers and reserved sessions.
It excludes page tables, pool rounding, activations and weights.
Grouped prefill and single-token decode round stored KV and the attention
result to BF16 and accumulate in FP32. The occupancy probe uses the kernel
compiled for the selected cache type and output layout.

On the generic unquantized BF16 path the decoder owns one workspace
for attention output and projection scratch. Attention runs after QKV
projection and before the output projection on the turn stream. Tensor
prefill writes BF16 values directly into the projection's column layout,
including zero padding to a 32-row multiple. The last layer can pass a
suffix of whole rows to the same kernel. For scalar work the storage holds
FP32 rows and the projection receives no scratch pointer. The following
normalization may reuse it after the projection. This removes one
`512 × query_width × sizeof(float)` reservation per instance. Quantized
and FP32-page plans retain independent buffers.

## Batched vocabulary projection

On BF16-page plans the decoder checks for space for
`max_sessions × vocab_size` FP32 scores after the final layer. It prefers
the expired query rows, then the projection workspace. The score projection
does not use temporary storage. If neither fits, one separate score row
serves requests in order. Inspection and allocation use the same test.

A raw vocabulary can now use the same batched readout and graph as an
encoded vocabulary. The raw kernel applies the isolated row's FP32 warp
reduction separately to each input. When a batch shrinks to three rows,
one BF16 projection can still share each weight across all three inputs.
For four contiguous input rows, RMS normalization can write four FP32
values per channel directly. Unpacked BF16 input projections and raw
vocabulary projection then use one aligned vector load per channel.
This keeps the original per-row reduction order and needs no transpose
kernel. Other batch widths, quantized matrices, packed column layouts
and misaligned staging buffers use the existing row-major path.
The worker chooses each request's last row after replay and can return
greedy IDs and sampling scores from the same graph.

### Independent KV append

For generic 16-token pages, a turn with exactly one new token per
sequence can append its own K and V inside attention. One query head
per KV group writes the slot. Every query reads the current input
directly with cache rounding and reads only older positions from the
pool. For multiple sequences the decoder uses this path when the number
of query blocks (rows times query heads) fits within one resident wave
and grouped attention has not reached its launch threshold. The worker
queries occupancy for the compiled inline kernel during plan preparation.
Its `decode_attention` diagnostics report SM count, resident blocks per
SM, registers per thread and static shared memory. Multiplying the first
two gives the grid capacity. The grouped prefill occupancy is separate.
Without a matching profile the planner estimates one block per SM.

For 64- and 128-channel heads the ungrouped kernel reads four history
positions per warp before updating softmax. Complete groups exclude the
current token. The tail handles the final partial group and the current
token with the same cache rounding as before. Each output warp merges
32 channels in the original accumulation order. No extra workspace or
change in page ownership is required.

Widths eligible for this optimization use separate graph slots for
independent and dependent turns. A prompt with several new tokens needs
a complete append before any query can read the new prefix. Prompt
partitions with the same total token count may reuse that dependent
graph. Other widths keep one graph per token count. These slots are
instantiated lazily, and the worker owns them for its lifetime.

Run `python3 extensions/dense-cuda/tests/paged_readout.py "$root/bin/muxrt"`
with PyTorch, safetensors and tokenizers for the synthetic test. It covers
exact buffer fits and one vocabulary entry over each limit. The native
worker itself requires none of these Python packages.

## Paged activation precision

Set `"paged_activation_dtype": "BF16"` in the plugin descriptor before
import to use BF16 activation boundaries on the generic unquantized
BF16 paged decoder. This applies to dense and routed layers. The default
retains FP32 activations where available. A resolved BF16 activation
plan must agree with its installed descriptor. Full-window and quantized
plans do not support this option.

Projections accumulate in FP32. Normalized inputs, projected values,
normalized and rotated Q/K and gated intermediate values round to BF16.
The rounded residual operands are added in FP32. The next RMSNorm uses
that sum directly. Only the next residual addition needs the saved sum
rounded to BF16. Keeping the sum in the existing float workspace also
preserves it across a pause. This changes numerical behavior without
reducing the memory reservation. Router scores and the vocabulary score
policy remain separate. Recheck exact token and task accuracy for each
checkpoint before enabling this option.

## Paged output precision

For unquantized BF16 weights with BF16 paged KV, set
`"paged_logits_dtype": "BF16"` in the installed descriptor before import
to round final vocabulary scores after FP32 accumulation. Both sampling
and greedy selection consume the rounded values, including on graph
replay. Ties select the lowest vocabulary ID in greedy mode. The scores
are still passed to the host as floats. This setting does not change
the precision of earlier activations, residuals or router scores.

The default is `"FP32"` for compatibility. New deployments record the
choice in worker options and the load report. The worker rejects a plan
that disagrees with the imported package. Older plans with no precision
field retain FP32. A BF16 output head can change token choices near ties.
See the [routed comparison](../../replays/evidence/agent-mix/bf16-matrix/routed/README.md#paged-output-precision)
for the observed accuracy limits.

## Single-copy BF16 projection storage

With cuBLAS and full BF16 reductions, importing Qwen3-0.6B or
SmolLM2-1.7B-Instruct now checks whether a second storage profile can
reduce the rounded pool grant. The plugin returns the usual `target`
and, when smaller, a named profile in `alternative_targets`. Import
stores both in the package's CUDA target array with the same files,
worker and session limits. Existing packages need reimport to gain
this option. Single-target imports retain the object schema.

On SM 12.0, the ordinary `resident` profile ranks ahead of
`single-copy` by plan ID when all other ranking fields tie. The
placement solver can select the smaller profile to fit the deployment
budget, including joint placement of multiple models. With stock descriptors the
resident profile offers row caches and the single-copy profile offers
measured views that require calibration. The decision
uses configured device capacity at resolution. A later drop in free
memory can still block launch. Check `plans[].profile` in
`muxrt resolve` output. There is no in-service conversion.

For [explicit calibration](../../docs/first-chat.md#optional-layout-calibration)
with `compare_profiles`, the resident target declares single-copy as
a smaller equivalent. Stock single-copy offers use a 256-row synthetic
probe, one plugin chunk, to place the views within each grant. The host
compares real workload timings across the two profiles, including lower
grants when possible. No probe length or cache limit is required in the
descriptor. Before calibration the stock single-copy plan stays bare.
Setting `bf16_prefill_cache` explicitly overrides these automatic offers.
Use `require_phase_gains` on each multi-output
batch to reject an improvement in completion that loses first-output
time. Without a profile comparison, selection retains the capacity
policy above.

Set `"bf16_single_copy": false` before import to skip the extra scan
or `true` to pin single-copy storage without additional caches.
Explicit projection cache settings also disable automatic selection.
Compact vocabulary storage remains independent.

On SM120, set `"bf16_prefill_cache": true` in the installed descriptor
before import to offer `prefill-attention-N` layouts. Leave
`bf16_single_copy` unset for automatic placement or set it to true to
pin the smaller profile. Automatic placement can use these views when
it directly selects single-copy or when `tune` with `compare_profiles`
measures them alongside the resident profile's row caches. Other pinned layouts are incompatible.
The host reserves every base allocation first, then can use spare capacity
for the original BF16 QKV and output projections of the first N layers.
Each layer costs `2 * hidden * (2 * q_size + 2 * kv_size)` bytes. Only the
full depth is a regular layout. Shallower depths are intermediate offers.
Without sufficient space even for one layer the base path still runs.

The worker copies the unmodified weights from upload scratch once at load.
Prefill can then skip restoration for those matrices. Decode continues to
read packed weights for every layer. The views last for the worker lifetime
and never change the KV allocation. This is an opt-in memory tradeoff.
Check `plans[].options.muxrt_resident_layout` in the resolved catalog.

### Measured prefill views

With `bf16_prefill_cache` enabled, set `bf16_prefill_probe_tokens` to a
representative total prefill length from 32 through 512 before importing.
Without this field, fixed attention views keep their original behavior.
A layout named `prefill-measured-T-N` has the same grant as
`prefill-attention-N`. T is the probe length. The worker can use that
grant across any registered BF16 projection site. Zero grant means no
probe. The layout remains fixed until unload.

With a probe configured, an optional positive integer
`bf16_prefill_max_mib` caps the view arena at import. The default
ceiling is the size of the attention projections. A lower ceiling
truncates the original ladder. Above that size the device backend
enumerates sums of whole QKV, output, gate/up and down projections,
bounded by the number of copies in the checkpoint. For example,
`prefill-measured-263-840mib` probes 263 rows with an 840 MiB arena.
These larger grants are intermediate offers. They use capacity left
after regular offers and remain subject to the shared pool limit.
With an explicit limit, only the highest affordable intermediate offer enters calibration.
The ceiling does not change the packed decode weights, and a worker
may leave part of the selected arena unused if savings are nonpositive.

At load time the CUDA backend uses actual packed matrices, synthetic
activations and private tuning state. It alternates three paired
measurements of direct and restored matrix products with CUDA events.
The median time saved per copy and each matrix size feed a bounded
knapsack solver. It maximizes estimated time saved within the grant,
skipping nonpositive savings and preferring lower charges on ties.
The solver assumes equal benefit across copies at a site. The worker
materializes the chosen views into its existing grant. Decode continues
to read packed weights. The ordinary kernel plans still validate actual
request shapes independently. Their timing keys include the measured
layout's length and copy counts.

The load receipt reports `bf16_prefill_probe_tokens`,
`bf16_prefill_grant_bytes` and `bf16_prefill_views` with dimensions,
per-copy bytes, available and selected counts and estimated savings in
microseconds. An oversized matrix that could not be tested reports zero.
The load receipt also reports `bf16_prefill_timings_restored`. With a
cache directory and complete release metadata, the worker can reuse
per-site time savings for the same device, runtime, math configuration,
worker, checkpoint, sites, probe length and grant. It solves placement
again and rebuilds every selected view from the original weights. Missing
or damaged records trigger a fresh measurement. No activation, weight or
request data is stored in the timing record.

Loading takes longer. Results can vary with cache history and concurrent
activity. Compare cold and warm cost before enabling this on a deployment.
Use [the worker replay](../../replays/benchmarks/native_stock/bf16_views.py)
with an installed plugin directory, model path, output JSON and
`--depth N` to compare fixed and measured placement within one budget.

### Packed representation

The CUDA backend stores 256 BF16 weights per tile. A sign and an
11-bit offset from the tile's smallest signless bit pattern suffice
when the range fits. Otherwise the tile stores its first three words
per lane unmodified and its fourth words in a separate area. One
metadata word per tile holds either the duplicated base or the
location of those fourth words. This preserves every BF16 bit.

During inspection the plugin reads whole row groups from each file.
The CUDA backend's [RowLayout](../../src/plugins/devices/cuda/native/include/muxrt/bf16_row_layout.hpp)
counts exception tiles on the CPU with no driver or CUDA headers.
The counter and device encoder share the tile size, magnitude limit and
word counts. Each tile costs 388 bytes plus 128 bytes for a spill.
Single-copy startup also scans the weights to check the declared
`bf16_projection_bytes` before upload. The pool includes space for
one original-order projection group (the largest is gate/up) and
one counter. Loading encodes each group on the GPU and reuses that
space. Decode reads the resident representation directly. Prefill
restores one group at a time into the same buffer for cuBLAS or
CUTLASS. The stream orders restoration and consumption. Restored
projections use the same full-reduction policy as resident BF16,
including short GEMM calibration on eligible builds and the final
layer comparison for long prompts. The original
model files remain unchanged.

Use this layout when the faster dual representation does not fit.
Inspection and load take additional time, and repeated reconstruction
costs bandwidth during prefill. A model with many exceptional tiles
can require more device memory than the plain uncached layout.
Compare the reported grant and measure the intended workload.

### Prefill with restored row panels

On SM 12.0 the CUDA backend queries the device L2 size. For single-copy
projections larger than half of L2, it can restore a panel of output
rows and multiply it immediately. The base panel must occupy at most half
of L2, remain a multiple of 256 rows and divide the matrix evenly.
The full reduction dimension is unchanged. Each product uses the
original output stride, so no merge kernel is needed. Scratch capacity
still covers the full matrix for the reference path.

At widths 2 through 512 the first eligible projection of each exact
shape compares each panel candidate against the full cuBLAS output.
The optional CUTLASS build adds 32 × 128 × 32 and 64 × 64 × 32
tiles alongside panel cuBLAS. Both use streaming loads for packed
data and exception words during restoration. The 32 × 128 tile uses
four 32 × 32 warps and three stages. The cuBLAS candidates and decode
retain ordinary loads. Each candidate reuses the same comparison buffer. A bitwise
mismatch disables only that candidate for this exact shape. The probe adds
one host synchronization and returns the original full product.

For 128–512 tokens and at least four base panels, CUTLASS can also
try a smaller panel. It uses the largest width up to three quarters
of the base panel whose output grid has a whole number of blocks per
SM. Widths below half the base panel are skipped. The last panel can
be shorter and keeps the original output stride. If the last group
of 64 tokens has 1–32 live rows the tile spans 32 tokens and 128
channels. Otherwise it spans 64 tokens and 64 channels. CUTLASS swaps
the operands for column-major output, so the first block dimension
indexes tokens. At 321 tokens, each 128-channel group requires 11 blocks.
With 36 SMs the smallest aligned panel needs 4608 channels and exceeds
a 4096-channel base panel. The planner skips the smaller candidate in
that case. At 263 tokens, 3072 channels give a 9 × 24 grid. The selector
uses the device SM count and L2 capacity, then checks the exact output
against full cuBLAS. After validation this candidate can execute from
a smaller scratch grant even if the other candidates no longer fit.

For an aligned smaller panel divisible by 256 channels the backend can
also split it into two equal buffers. A second stream restores the next
half while CUTLASS consumes the current one. A captured CUDA graph
orders all loads, reads and reuse on the two streams. Each projection
site retains only its last graph. Changing dimensions, input, output
or scratch address replaces it. Layers with different packed weights
can reuse the graph because a small kernel publishes the current source
address in the loan before every launch. The two buffers and this
pointer must fit within the original base panel budget. A grant that
only fits the smaller panel can still use the serial candidate.

After a match, the worker times three real layer launches per variant,
including restoration and multiplication. The lowest median wins.
The base build uses up to six launches and the CUTLASS build
uses up to eighteen. Timings share eight-width buckets and follow the ordinary
refresh policy. This comparison takes precedence over
short CUTLASS tuning for eligible projections.

At 513–4096 input tokens, a matrix spanning at least four of the
original panels can use smaller panels of at most one quarter of L2.
The backend times panel and full cuBLAS including restoration, taking
three samples each. Timing decisions share groups of 32 input lengths.
Each exact length still needs its own bitwise comparison. The output
can fill the entire arena. During validation the backend saves a strip
of the full reference in the unused part of weight scratch, checks
the strided panel output in place and restores the reference strip
even on a mismatch. The selection requires no extra GPU allocations.

Insufficient scratch, ineligible dimensions and wider inputs fall
through to the ordinary projection path. Decode stays unchanged.
One matching input cannot prove equivalence on every later layer.

Run the [CUDA check](../../replays/benchmarks/native_stock/bf16_panel.cu)
with the CUDA 13 cuBLAS headers and runtime library on the test device.
Repeat with the CUTLASS and CUDA CCCL include paths and
`-DMUXRT_SHORT_BF16` to exercise the additional tile and panel variants.

```bash
nvcc -O3 -std=c++17 --default-stream per-thread -arch=sm_120 \
    -Isrc/plugins/devices/cuda/native/include -I"$MUXRT_CUBLAS_ROOT/include" \
    replays/benchmarks/native_stock/bf16_panel.cu -ldl -o /tmp/muxrt-panel
/tmp/muxrt-panel
```

## Optional compact BF16 vocabulary

For a tied, full-window BF16 checkpoint with full reductions, a package
author can set `"bf16_compact_vocab": true` in the plugin descriptor
before import. This option is off by default. It applies to the shared
embedding and language model head. It does not change projection cache
depths directly. A smaller resident footprint can let the host select a
larger cache under the same budget.

The loader groups consecutive BF16 words into tiles of 256. For each
tile it rounds the minimum signless pattern down to a multiple of 256.
If all signless patterns fit in an 11-bit offset from that base, the
tile stores those offsets and the original signs in 384 bytes. Otherwise
the tile keeps all 512 bytes in the existing transposed order. Each tile
uses a four-byte descriptor with an offset in units of 128 bytes and a
base or raw marker. Embedding lookup and logits consume the same table
and reconstruct BF16 bits before arithmetic.

Inspection scans the embedding once to account for the exact device
payload and descriptors. Upload packs in bounded host chunks without an
uncompressed device copy. The worker checks `bf16_vocab_bytes` against
the package before loading. The option requires a source table of at
most 2 GiB, and fails import if encoding plus descriptors would not
save space. Extra file reads, host packing and GPU address lookups can
increase startup time and request latency. Reimport after changing it.

## Optional BF16 projection tuning

Set `MUXRT_CUTLASS_ROOT` to a local CUTLASS source directory containing
`include/cutlass/gemm/device/gemm.h` when building the dense worker with
cuBLAS headers. This compiles four direct Tensor Core tiles with FP32
accumulators. The default build requires
no CUTLASS checkout. The extra code adds no shared library or device buffer.
Reimport the model after replacing an installed worker.

On SM 12.0 the full-reduction BF16 plan delegates short projections
to the CUDA backend's `ShortBf16Plan<4>`. The plugin still controls
eligibility. The 1024- and 2048-channel plans offer QKV, attention
output, gate/up and down projections. The 2560-channel plan offers
down only. Decode, compact tails and NVFP4 keep their original paths.

On the 2560-channel plan, a short down projection can coincide with
the first compact-tail check. Both checks run independently. The tile
comparison covers all rows against cuBLAS. The tail comparison checks
the first two full-product rows against a two-row cuBLAS reduction for
each of attention output, gate/up and down. A mismatch in any of the
three prevents compact execution for this span count and length.
A single probe cannot guarantee equivalence for every future input.

The [BF16 SwiGLU dispatcher](../../docs/model-packages.md#optional-flashinfer-bf16-swiglu)
can time a FlashInfer candidate against the native packed activation.
Set `MUXRT_FLASHINFER_INCLUDE` at build time to opt in. The backend
checks occupancy at load time and keeps the choice local to this worker.
The scalar decode and NVFP4 activation paths are unchanged.

The worker owns one plan for a single device and cuBLAS policy. It
tracks up to four distinct output and input channel pairs (M, K), with
independent numerical checks for each eligible token count N.
Timing decisions use groups of eight adjacent lengths ending at multiples
of eight. The first group contains only 32 within the supported range.
Groups stay inside tile boundaries. The winning implementation can
still vary within a group, so sharing a timing decision trades exact
per-length speed selection for fewer calibration runs.
When only a few layers retain direct weights, a turn can end before
all candidates have run three times. The direct projection plan keeps
completed samples per site and shape bucket across turns, just like the
panel plan. Eligibility still requires an exact-shape numerical check.
Only complete comparisons survive a worker restart.

The direct plan compares cuBLAS with up to two CUTLASS tiles.
Tile sizes below are tokens × output channels × reduction depth. For
K > 2M and N up to 128 the candidate is 64 × 32 × 32. Other products
through 256 tokens use 64 × 64 × 32. For K ≤ 2M the plan also tries
32 × 128 × 32 in the first 32 rows after the 64, 128 and 192 row
boundaries. That alternate uses four warps covering 32 output channels each
and three pipeline stages. For 257–512 tokens, the candidates
depend on the number of live rows in the last group of 64.

| Live rows | Channels | First tile | Second tile |
|---|---|---|---|
| 1–32 | M > K | 32 × 128, four warps | 64 × 64 |
| 1–32 | M ≤ K | 32 × 128, two warps | 32 × 128, four warps |
| 33–64 | All | 32 × 128, two warps | 64 × 64 |

Each tile reduces 32 channels per step. The two-warp tile uses four
pipeline stages and covers 64 output channels per warp. The four-warp
variant covers 32 output channels per warp. Both cover 32 tokens.

For 513–1024 rows the direct plan considers the four-warp 32 × 128
tile only when 1–32 rows of the last 64 are live and the output
channel count is divisible by 128. The first completed turn at that
exact length stays on cuBLAS. On a repeat the worker can compare one
full product against the candidate using existing projection scratch.
A later turn may time the candidate after the bitwise check passes.
Neither demand nor numerical clearance survives a restart. A cached
cuBLAS winner can bypass the comparison. Lengths above 1024 retain
the existing cuBLAS path.

The direct plan uses timing key `bf16-short-v6` to prevent reuse of
measurements for a different tile. The separate panel plan retains its own
eligibility rules. Lack of slots or comparison space falls back to cuBLAS.

A cached cuBLAS winner can skip the probe on another length in the
same group only when all applicable candidates have timings. Otherwise
the plan checks each tile against one layer of cuBLAS output, reusing
the same comparison buffer. Each mismatch sets its own bit in a single
flag. The worker queues one flag copy per site to pinned host memory
and retains cuBLAS output until the caller's completion barrier,
including a cooperative pause. The four flags occupy 16 host bytes.
A mismatch disables only that tile for the exact shape. One matching
input cannot establish equality for every weight and activation.

The plan times three rounds of the eligible implementations on real
layers, using six or nine launches. The lowest median GPU time wins
with ties favoring cuBLAS. An incomplete round cannot publish a new
choice. The three-way table uses a new cache key. Numerical clearance
must be repeated after a worker restart.

This build was tested on one RTX 5060 Ti with CUDA 13.0 and CUTLASS 4.5.0.
Use the [replay](../../replays/evidence/agent-mix/bf16-kernels/short/README.md)
to check the target device before adopting this build.

## Four concurrent sessions

Pass `--max-sessions 4` after the output directory on import to
enable four independent sessions on the BF16 KV plans, including generic
paged BF16 and the supported full-window profiles. The default is two. The plugin declares the
generation batch width separately from the opening width. The generation runner
owns page leases. Inspection budgets additional KV, page tables,
suspended residuals and per-session terminal buffers. A 4B model
with four 1024-token sessions needs 576 MiB for KV alone.

Prefill defaults to a 2048-row workspace. Four-session full-window imports
publish a base opening width of two through `open_batch_limit`. The
full-reduction BF16 plans also declare `open_batch_expand`.
The resident profile can share a single forward pass across three or
four fresh prompts when each contains 2–128 IDs. The decoder gathers each final hidden row
separately for readout. The Qwen3-4B path shares the projections and
applies its optional CUTLASS tile to the combined row count.

On full-window BF16 row-cache plans, a fresh three- or four-way opening
compares pairs of token sequences. It selects one group and prefix length
that can skip the most duplicate queries, with a minimum saving of 32 rows.
The earliest member of that group computes the prefix once. Other requests
stay in place and keep their own queries.
Every request keeps at least one private query for readout. Followers use
absolute positions and receive copies of the prefix keys and values in
their own pages before attention at each layer. A pause also restores the
prefix residual into each follower's private slot. Cancellation, reuse and
resumption therefore have no dependency on the source request. No page
addresses or prompt data are cached across requests by this optimization.
Admission, KV grants and reported token work still cover the original
prompts. The savings apply to computation within that forward pass.

The single-copy profile restores weights from packed tiles for each
prefill. To avoid restoring the same layer twice for mixed lengths, it
uses `open_batch_work` with an unpadded 2048-token limit and permits
2–1024 IDs per input by default. For example, 768, 256, 640 and 384
tokens fit together. Increasing the last length to 385 leaves that
request for the next opening. Queue order, time budgets and free
sessions still apply. The worker checks the total again before writing
the shared workspace. This can delay the first pair's response. Set
`bf16_opening_limit` to 128 before import to retain the old behavior.
Reimport to publish the new rules to the scheduler.

The following options apply to full BF16 reductions. Set them in a
separate installed descriptor. Both are absent from the stock installation.

* On the 2560-channel profile, `bf16_post_norm` accepts `"grouped"` (the 512-thread default) or
  `"striped"` (256 threads). Both use FP32 for the reduction. The
  summation order can change generated answers. Inspection records the
  resolved choice in worker options even when the descriptor omits it.
  The worker rejects a missing or conflicting plan value. Reimport after
  changing the descriptor. See the [answer comparison](../../replays/evidence/agent-mix/bf16-matrix/next-subjects/README.md)
  before choosing a policy for reference compatibility.
* `"bf16_opening_limit": 256` sets the maximum length of each input
  eligible for a shared opening. The 2560-channel profile accepts 2
  through 256. The 1024-channel grouped-query and 2048-channel multi-head
  profiles accept 2 through 1024. For these two profiles, values above
  512 increase the projection and activation workspace to four times
  the configured input length in rows. The per-session context, KV
  grant and 1024-token chunk stay fixed. A higher base grant can leave
  fewer optional weight views available under the same memory budget.
  Import with `--max-sessions 4`. A calibrated plan may narrow this
  bound. Increasing it can raise average time to first token even
  when the last request starts streaming earlier.

Keep the original installation for controls. Re-import each package after
changing these options. Neither option applies to NVFP4.

Full-reduction row-cache profiles explicitly set the cuBLAS workspace
to zero. With the original 4 MiB, different batch sizes could change
the BF16 result even with FP32 reductions. The worker now shares the
projection GEMMs, normalization, rotary, activation and readout launches.
Grouped-query attention uses at most two causal spans per launch.
Multi-head attention uses one. All spans retain their absolute
page-table offsets. The other full-window plans retain their original
workspace and arithmetic.

The wider opening can deliver the last first token sooner while delaying
the first pair. For latency-sensitive deployments, omit the expansion
rule from the resolved plan to keep the two-request opening limit.
See the [timing and output checks](../../replays/evidence/agent-mix/bf16-matrix/stable/README.md).

Other openings retain the two-request limit. Long, mixed, resumed and
incomplete rows in a wider worker call still split into pairs. The
scheduler owns ticket order and available slots, while the decoder
independently checks row eligibility and owns the span boundaries.
Independent one-token rows use one CUDA graph per active
width, including three when one of four requests finishes. SM120
BF16 cached projections reuse a weight traversal across the live
rows. Split attention keeps separate partials and page IDs for
each row. Vocabulary readout and greedy selection also cover the
active width. Check an installation with
`python extensions/dense-cuda/tests/four.py ROOT MODEL`.

For four simultaneous logits on the 1024-, 2048- and 2560-channel
full-window paths, one warp computes two vocabulary rows from the same
normalized inputs. The readout kernel dispatches by hidden size. This
preserves the per-output reduction order and uses no extra device
allocation. Other hidden sizes retain the single-row kernel.

## Optional longer context

For the Qwen3 BF16 KV plans, including 4B NVFP4, pass
`--context-tokens 2048` or `--context-tokens 4096` on import.
Each deployment has its own profile. Reimport into a new directory
to change the memory plan. The default is 1024 tokens per session.
Inspection rejects unsupported sizes and checks the checkpoint's
maximum position count.

The plugin owns the rotary table and KV storage for all sessions.
Only those tables and page IDs grow with context. Each prefill span
still holds at most 1024 rows per session. At 4096 the 4B KV pool
uses 1152 MiB across two sessions. Decode reuses the same partial
buffers and merges up to four 128-token tiles per partition with
eight partitions (eight tiles with four partitions).

## Full-window Qwen3-0.6B BF16

The tied 28-layer shape with 1024 hidden channels, a 3072-channel MLP
and 16 query heads over eight KV heads now uses a 224 MiB BF16 page
pool across two sessions when cuBLAS is available. Each KV head stages
pages for two warps. Single-token turns split attention across the
context. Prefill can use the entire 1024-token context.

On SM120 the model advertises an optional `row-cache-28` layout.
The device kernels retain original BF16 matrices for GEMM and cache
256 values per tile for vector products. Each tile uses
its minimum BF16 magnitude bits as a base. When all deltas fit in 11 bits,
the sign and delta suffice to recover each value exactly. Other tiles read
the last pair per lane from the original weights. Both GQA and MHA stream
the packed payload during resident decode and load the base normally.
The 16-lane and 32-lane reductions can differ numerically from GEMM.
Two independent decode rows share each loaded tile with separate FP32
sums. Both batch widths use eight attention partitions. A two-token
prompt still uses causal span attention. The 1024-channel RMSNorm applies
the learned scale before the BF16 store. It combines even and odd channel
squares separately across four 256-channel stripes before reducing across
a warp. A layer consumes a BF16 residual. Its attention and MLP additions
stay in FP32 through normalization. The next attention addition reads the
rounded carry. This also applies after a prefill interruption because the
saved residual retains the unrounded sum. See the [compiled BF16 comparison](../../replays/evidence/agent-mix/bf16-matrix/residual/README.md)
for results against vLLM and the previous MuxRT arithmetic.
See the [local comparison](../../replays/evidence/agent-mix/small-window/README.md)
for memory, speed and answer changes. Reimport local weights to update
the checkpoint's plan and worker.

## Full-window Qwen3-4B BF16

The native dense worker can process the entire 1024-token window in
one turn for the tied Qwen3-4B BF16 shape. Its two sessions share
a 288 MiB BF16 KV pool of 16-token pages. The CUDA device plugin owns
the optional cuBLAS API and the per-instance handle. The model plan
owns projection order, activation rounding and the layer schedule.
It requests 4 MiB of GEMM workspace from the same fixed pool as the
other buffers. Decode keeps the CUDA graph and uses original-order
weights. Short and packed turns use the position table for every row.

The shipped `qk-norm/plugin.json` uses `"bf16_reduction": "auto"`.
One installation can import both Qwen3-4B BF16 and Qwen3-4B-NVFP4.
Inspection resolves the policy before the model is loaded.

| Descriptor | Resolved behavior |
| --- | --- |
| `auto` | Use full reductions for eligible full-window BF16 projections when cuBLAS exports `cublasSetMathMode`. Otherwise retain the original plan. |
| `full` | Require that BF16 plan and math-mode support. Reject NVFP4, unsupported BF16 shapes and incompatible libraries. |
| Key omitted | Preserve the vendor default for existing descriptors. |

The resolved plan carries `bf16_reduction=full` only when enabled.
The worker checks the concrete option against the packaged checkpoint
and descriptor before loading and sets the handle once before graph
capture. This disallows reduced-precision intermediate reductions in
cuBLAS BF16 projection GEMMs. Output type, KV storage, workspace size
and the base plan are unchanged. Reimport to apply a new policy.
For the CUDA 13 inspection test use the installed plugin and three
local checkpoint paths.

```sh
python3 extensions/dense-cuda/tests/reduction_policy.py "$root/plugins/qk-norm" "$BF" "$FP" "$SMALL"
```

### Qwen3-4B BF16 decode caches

On SM120 with full BF16 reductions the worker can reuse a weight
traversal across two to four independent decode rows. Every input has
separate FP32 accumulators. The original BF16 matrices stay resident for
prefill. Inspection advertises optional layouts in increasing memory
order. The host reserves the chosen grant before loading and can retain
a smaller layout or the base plan when memory is tight.

| Layout | Extra MiB over base | Cached matrices |
| --- | ---: | --- |
| gate-cache-16 (opt-in) | 1152 | Gate and up in the first 16 layers |
| gate-cache-18 | 1296 | Gate and up in the first 18 layers |
| gate-cache-36 | 2592 | Gate and up in all 36 layers |
| projection-cache-36 | 5252 | Full gate cache plus QKV, attention output and down |

The largest layout adds 2660 MiB over the full gate cache. It uses the
same row encoding as the small model for the additional projections.
Each group of 256 weights occupies 97 words. If all values fit, the
kernel restores the exact BF16 bits from the packed codes. Exceptional
groups keep three raw pairs per lane in the cache and read the fourth
from the original matrix. QKV and attention output use 16-lane sums.
The down projection uses a 32-lane tree for two to four inputs and
keeps cuBLAS for one input. Each decode attention row uses eight
partitions. The larger cache leaves the existing KV and temporary
workspace budgets unchanged. Reimport to obtain the new layout offer.

The full BF16 plan also uses a 512-thread post-attention RMSNorm.
Each lane reads eight contiguous elements. It rounds the incoming
residual to BF16 before adding the attention projection in FP32. The
first reduction combines two squares with a fused multiply-add, followed
by sums at distances four and one. This order applies to both prefill
and decode. The normalization after the MLP keeps its existing order
with separately rounded squares. The vendor-default and NVFP4 plans retain
the 256-thread post-attention path. Reduction order can change token
selection even when the model, data types and decoding policy agree.

The full-window plan builds a 512 KiB rotary table from the model's
theta when loading the worker. Prefill and decode index it by absolute
token position, including after a pause and across unrelated sessions.
Each of the 1,024 positions stores 64 cosine and sine pairs rounded to
BF16 and represented as floats. Only decode stages K and V before
attention, so each staging buffer holds two rows. Span prefill writes
directly into paged storage. The fallback path retains full staging.

The full-window decoder allocates one workspace for successive operations.
Span queries and attention results use adjacent 16 MiB regions. During
decode the query occupies a separate small buffer, so split attention
can use the first region for partial results. After attention, the
NVFP4 path packs the attention output into the first region while the
source stays in the second. The BF16 MLP later uses 38 MiB for its
intermediate activation. The shared allocation therefore totals 32 MiB
for NVFP4 or 38 MiB for BF16. The projection output, live residual
and suspended sessions all have separate storage. Inspection uses the
same buffer sizes as the allocator.

The full-window path stores rotary queries in BF16 during span prefill.
The rotary kernel processes two adjacent channels and their partners
64 channels away in each lane. This keeps paired BF16 loads and stores
aligned. It folds adjacent squares locally after the distance-two and
distance-four sums to preserve the four-stripe decode reduction.

With eight head groups the CUDA attention kernel interleaves groups
at 16 query tiles for singles and 48 tiles for pairs. It schedules
excess tiles from the longer input first, then alternates between
the two inputs at equal tile depth. The host launch geometry, session
boundaries and KV page table stay unchanged. These thresholds were
measured on an RTX 5060 Ti. Smaller grids retain head-local ordering.

For aligned BF16 attention output, each lane rounds two neighbouring
channels together and writes one 32-bit word. The CUDA kernel keeps
scalar stores for FP32 output and BF16 views offset by two bytes. This
path also prepares BF16 attention values for NVFP4 prefill.

Each block computes attention for up to 16 queries. The newest 128-key
span reads only the 16-token pages visible to at least one query in the
block. Earlier spans retain all eight pages. The original softmax order
and per-query causal mask apply, including for unaligned resumed windows.
For long prompts all layers still append every KV row. Only the terminal
query of each session feeds the final readout. The worker can therefore
skip earlier queries and unused final-layer projections. The NVFP4 path
uses this for batches of at least 128 tokens with split-K disabled.
The BF16 path checks for a smaller final projection at 512 tokens
for one prompt and 288 total tokens for two prompts. At the first
layer it compares the first two rows of the output, gate/up and down
projections against a separate two-row GEMM, bit for bit. Any mismatch
keeps full dimensions. The worker caches that choice per total length
and session count until unload. Shorter batches keep full projections.

Even for a single prompt, two rows keep cuBLAS from selecting the
one-row matrix-vector reduction. Only the final query runs attention.
A zero attention vector and a copy of the last residual fill the unused
row. Only the real result is written back. The first-layer check samples
representative data and cannot prove equivalence on every input.

The worker always ships compute_80 PTX. When nvcc accepts compute_120f
the build includes a second PTX image with family-specific instructions
for Blackwell GPUs such as the RTX 5060 Ti. The installed driver selects
the compatible image. This allows the CUDA FP4 conversion intrinsics to
use native instructions. NVFP4 still requires the matching cuBLASLt
runtime and an already quantized checkpoint.

During NVFP4 prefill and decode, RMS normalization writes E2M1 activation
codes and E4M3 scales straight into the projection scratch buffer.
The first layer prepares its own QKV input. Later layers consume the
previous layer's output with the next QKV scale. Post-attention RMS
also packs the gate/up input. Both use the same BF16 rounding and
scale conversion as separate packing. A resumed prompt rebuilds packed
input from its saved residual. The final compact span uses the gathered
tail residuals. Cached QKV and gate/up projections use SM120 tiles for
one through eight active rows, including compact gate/up inputs. A
multi-token prompt still runs causal attention across the full span.

Decode also packs the output projection input while merging attention
partitions. Each lane accumulates four adjacent channels in the same
partition order. The CUDA backend supplies the reduction and the model
plugin supplies the four-channel store. It rounds to BF16 before forming
E2M1 codes and per-16-channel E4M3 scales. The output uses the existing
attention buffer, separate from the partition scratch. This saves one
packing launch per layer at both decode widths.

NVFP4 keeps eight attention partitions at both widths. Each active
partition covers one 128-token tile. A peer leaving a long generation
therefore preserves the single-row reduction before E2M1 packing.
BF16 retains the scalar store and the width-dependent policy of eight
partitions for one row and four for two. Both policies reserve the same
scratch. Other projections and mixed prefill can still depend on shape.

Build with CUDA and cuBLAS headers. The script looks in
`$CUDA_HOME/include` by default. Set `MUXRT_CUBLAS_ROOT` to an SDK
prefix with `include/cublas_v2.h` for separate header installations.
At inspection and execution the CUDA adapter tries the system loader
first for each cuBLAS 13 library. A missing library triggers an absolute
prefix lookup under `MUXRT_CUBLAS_ROOT`, `CUDA_HOME`, the user data
directory and `/usr/local/cuda`, in that order. A library that loads
but lacks required symbols remains unavailable. The worker never adds
the checkpoint or current directory to the search. The release archive
does not embed build paths or redistribute these libraries. Run
`plugins/qk-norm/worker --check-libraries` to see the resolved support.
See the [offline installation guide](../../docs/first-chat.md) for paths
and the distinction between build and runtime capabilities.

Without the headers at build time or the runtime library at inspection
time, the worker selects the existing 256-token plan with FP32 KV.
Other shapes and quantized checkpoints retain their previous paths.
Check the selected plan before importing with the following command.

```sh
plugins/qk-norm/worker --inspect "$HOME/models/Qwen3-4B" plugins/qk-norm/plugin.json | jq .target
```

The full-window plan reports `chunk=1024` and the load receipt includes
`projection_plan=full-window`. The FP32 KV fallback has a different
numerical profile. Compare each with an appropriate reference.

## Native profile ABI 1

An installed profile may supply a nonempty `matches` object instead of the
model type and architecture pair. Every listed top-level configuration
field must match exactly. Ambiguous matches fail. A profile may supply
`tasks` to replace the default `["generate"]` on import. Only generation
profiles can use chat. Installing the [DDPM profile](../ddpm-cuda/plugin.json)
adds the `diffuse` task without changing the host.

Chat profiles may map attachment names to tokenizer markers in
`attachments`. The CLI reads local files as byte arrays up to 1 MiB total,
inserts their markers before user text in key order and sends the bytes
under `input.attachments`. The worker validates and interprets them.
See the [Omni profile](../omni-cuda/plugin.json). No checkpoint supplies
file paths for attachments.

## Text adapter ABI 1

1. The CLI reads the checkpoint's `config.json`. Exactly one installed
   `plugin.json` must match `model_type` and the single entry in
   `architectures`. Each profile supplies `abi`, `model_type`,
   `architecture`, `prefix`, `suffix` and a string array `stops`.
   The text adapter tokenizes prefix, user text and suffix together with the
   checkpoint's `tokenizer.json`. Stop markers must exist in that vocabulary.
2. The trusted executable `worker --inspect CHECKPOINT PLUGIN_JSON` validates
   configuration, data types, dimensions, file layout and required parameters
   without reserving a GPU. Return a single JSON object on stdout with
   `files` (flat data filenames including `config.json`) and `target` (the
   native CUDA plan settings). Fail with nonzero status and a diagnostic
   on stderr. Inspection must never load code from the checkpoint.
3. The product creates a regular [model package](../../docs/model-packages.md)
   in a private staging directory. It copies the installed worker and profile,
   links the data, and sets the executable entry itself. No model repository
   scripts or templates are evaluated. Keep both the plugin directory and
   deployment cache private. Executable plugins run with the user's permissions.
4. On activation `worker` with no arguments speaks the existing native model
   protocol. The CLI calls the standalone SDK. Imported deployments can also
   use the shared service. The request task is `generate`. Input contains
   `input_ids`, `max_new_tokens` and optional `stop_ids`. Output contains
   `token_ids`. Stopping includes the generated stop token. The chat adapter
   hides special tokens when decoding.

To support a new layout, install a separate directory with its own worker and
descriptor. No engine edits or changes to the default recipe are required.
These two profiles share one implementation. The `qk_norm` flag is private to
this implementation. A different plugin can implement its own forward and
state transitions. Other task types continue to use the general package ABI.

## Dense CUDA worker

The Qwen3 profile normalizes queries and keys. The plain profile is for
SmolLM2-Instruct's Llama layout and chat format. Do not infer compatibility
with all Llama checkpoints from an architecture name. The loader requires
rank-one and rank-two tensors, bias-free projections, standard split-half
RoPE and SiLU. It checks offsets and exact required parameter shapes before
loading weights. Dense and Omni reserve destinations on the worker thread,
then dispatch file ranges in offset order to at most four readers. Each
reader uses up to 4 MiB of host staging memory. The loader falls back to
pageable buffers if pinned allocation runs out of memory. After the readers
finish, the worker packs tiles in place and releases the staging buffers.
The compact path keeps FP32 residuals. For the cache see
[paged KV precision](#paged-kv-precision).
The plain profile can also use BF16 KV pages with cuBLAS full reduction
for tied BF16 models with hidden width 2048, feed-forward width 8192
and 32 independent 64-channel heads. It shares the row projection path
with the small Qwen3 profile. Each decode row has its own page table.
For these 64-channel heads the shared attention kernel splits each
unnormalized softmax weight into a BF16 value and its BF16 residual.
It multiplies both terms by the same BF16 values and accumulates in
FP32 before normalization. This adds a second value product during
both prefill and decode. Queries, KV pages, model weights and attention
output remain BF16. Rounding can change the selected token.
For two to four contiguous prefill ranges, the CUDA device plugin launches
one MHA64 grid per layer. It chooses the warp count from total rows, heads
and device SM count. Every range rounds up separately to whole blocks,
so even a short final tile reads just its own page table. The caller
passes exclusive row ends on the host. No new device scratch is required.
Set `MUXRT_BENCH_MHA=1` when running the MHA64 test to time the separate
and combined launches with CUDA events after the equivalence checks.
On SM120 the planner may reserve an additional 2328 MiB for 24 layers
of projections. Each 256-weight tile stores the minimum BF16 magnitude
bits and 11-bit deltas when they fit. Wider ranges retain three pairs
per lane and read the fourth pair from the original weights. The cache
preserves the original weights and is optional under memory pressure.
On full-reduction BF16 row-cache profiles, terminal prefill with one to
four spans and at least 256 total rows may compact the final output and
MLP projections. KV updates always cover all rows. The
shared CUDA TerminalRows helper validates the current offsets and gathers
each final context and residual into existing scratch.
One span uses a duplicate row to keep the two-row GEMM. On first use
per span count and total length, the worker also computes the full
result and compares the final FP32 residuals bitwise before readout.
It returns the full result on that turn and caches the compact choice
only on equality. Subsequent compact turns also restrict final-layer
attention to each span's last query. One launch receives up to four current
offsets by value and writes those rows at their original positions. It
keeps the prefill reduction and reads the full causal KV history. Both
the first comparison and any fallback still compute attention for every
query. This probe adds a synchronization and cannot guarantee equivalence
on every later input. The policy expires at worker unload.

Run `tests/mha64.cu` and `tests/row_offsets.cu` with the native CUDA
include directory, then `tests/four.py ROOT MODEL` and
`tests/context.py ROOT MODEL` against the installation.

`model.embed_tokens` supplies the readout when embeddings are tied.

The default native generation runner owns two sessions, 1,024 positions per session,
16-token pages and up to 256 prompt tokens per session per step. The attention kernel receives
a packed page-ID view. Decode batches can contain two requests. The shared
scheduler owns admission and can reduce concurrency. The CUDA worker reserves
the weights it loads, both cache planes for every layer, full-width prefill
buffers, projection scratch, sampling and page metadata. A tied output head
uses the embedding allocation even when serialized twice. The CUDA adapter
adds allowances for context, driver, pool rounding and alignment. The
CPU reservation describes the worker, excluding the client and disk cache.

### Qwen3 weight layout

The default checkpoint uses BF16 throughout. For an externally prepared
Qwen3 weight-only INT8 checkpoint set this exact field in `config.json`.

```json
{"quantization_config":{"quant_method":"dense-w8-row-v1"}}
```

Every layer must provide all seven projections (`q_proj`, `k_proj`,
`v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) in SafeTensors.
For each projection `P` of shape [out, in], store row-major signed I8
`P.weight` and F32 `P.weight_scale` of shape [out, 1]. Each effective
weight is its code times the corresponding positive finite row scale.
The zero point is zero. All other tensors including the readout remain
BF16. The inspector checks names, shapes, ranges and dtypes. The loader
checks the numeric scale values while reading the data. Existing import,
prepare and run commands apply unchanged.

The worker keeps codes and scales in the fixed GPU pool. Decode reads
eight signed bytes per lane for 256-column aligned inputs. Single-token
projections at widths 2560, 4096 and 9728 use streaming loads to limit
cache pollution from weight rows. Prefill assigns two or four warps to a tile of
32 tokens and 64 channels. Adjacent blocks reuse the same weight rows
through L2. Each 16-byte code copy hints a 128-byte L2 fetch for
subsequent columns. XOR addressing permutes aligned vectors within rows
so two alternating buffers fit in 12 KiB per block, including 4 KiB for codes.
The warps expand pairs of codes directly into BF16 operand registers
for m16n8k16 Tensor Core instructions. Both paths apply the
scale to the FP32 dot product before residual addition. The model package
owner supplies the checkpoint and validates its quality. This layout is
specific to the Qwen3 profile.

The CUDA backend owns event allocation and pair selection in
`muxrt/kernel_pair_tuning.cuh`. The dense plugin supplies equivalent
projections and their shape keys. Each site measures one bucket per
turn. A trimmed final layer uses its own bucket's cached choice or the
primary kernel when another bucket is being measured. No event from
that layer contributes to a different bucket. The caller records on
the launch stream outside graph capture and finishes after its normal
completion barrier.

After 64 completed turns reusing the leading bucket at a site, the
next eligible turn measures both kernels again, starting in the
opposite order. This interval bounds the frequency of complete
comparisons and is a policy choice, not a measured optimum. During a
refresh the previous winner handles launches beyond the six probes.
A partial comparison leaves the previous choice in force and retries
on the next eligible turn. No additional CUDA events or synchronization
are required. The short BF16 plan only times shapes that already
passed their exact-shape comparison.

For aligned W8 prefill above 16 tokens the decoder times both warp
counts on the active GPU. It alternates them for six real layers, using
four warps for the rest of that first turn. At the existing completion
barrier it compares three timings per variant by median. QKV, attention
output, gate/up and down have separate choices for each 32-row bucket.
An interrupted turn discards pending samples. Sampling uses up to 48
reusable CUDA events and requires no extra model forward or projection
scratch. Decode and
BF16 weights bypass this W8 comparison. Both variants use identical FP32 accumulation
order and the same low BF16 correction.

When both hidden and intermediate widths are multiples of 256, the
W8 prefill kernel pairs 32 gate channels with 32 up channels. Each
warp applies SwiGLU to its own accumulators, rounds the product to
FP32 and writes the high and low BF16 terms directly in the order
consumed by the down projection. Both terms fit in the existing gate
buffer. The unfused path remains available for other widths and decode.

On a single W8 sequence, after all KV rows are appended in the last
layer, only its last hidden row feeds the vocabulary projection.
The decoder retains the final 32 rows for the attention output and
feed-forward projections when the turn exceeds 32 tokens. This keeps
the same tensor arithmetic as the full turn. Batched sequences keep all
rows because their readout positions differ.

For W8 models with a hidden width divisible by 256 and at most 8192,
the worker encodes the BF16 vocabulary matrix in place after upload.
A warp can read 384 bytes per 256 weights when every biased exponent
is between 108 and 123 inclusive. Other groups retain all 512 bytes.
A four-byte mask per vocabulary row selects the representation. This
reduces read traffic on eligible groups and keeps the full allocation.
Shared embeddings use the same decoder. The checkpoint, FP32 reduction
order and BF16 values are unchanged. The benefit depends on the weight
distribution and device bandwidth.

Run `python3 extensions/dense-cuda/tests/w8_layout.py "$ARCHIVE"` for
header checks, `python3 extensions/dense-cuda/tests/mixed_layout.py "$ARCHIVE" "$MODEL"` for
a three-layer mixed-precision GPU comparison against CPU FP64, and
`extensions/dense-cuda/tests/check.sh "$ARCHIVE" "$MODEL" qk-norm`
for the CPU FP64 comparison with a real checkpoint.

### Compressed-tensors channel W8

The Qwen3 plugin also accepts a shared SafeTensors layout with the
following `quantization_config`. The single group name is arbitrary.

```json
{
  "quant_method": "compressed-tensors",
  "format": "pack-quantized",
  "quantization_status": "compressed",
  "ignore": ["lm_head"],
  "config_groups": {
    "group_0": {
      "targets": ["Linear"],
      "weights": {
        "num_bits": 8, "type": "int", "symmetric": true,
        "strategy": "channel", "dynamic": false
      },
      "input_activations": null,
      "output_activations": null
    }
  }
}
```

The ignore list must contain `lm_head`. It may also contain exact
projection module names such as `model.layers.0.self_attn.o_proj`.
Each ignored projection supplies a BF16 `weight` with its original shape.
Q, K and V must all have the same storage type within a layer, as must
gate and up. The attention output and down projections may be selected
independently. At least one projection must remain W8. The inspector
rejects unknown names, duplicates, patterns, and inconsistent storage.
The decoder reports the BF16 exceptions under `bf16_projections` and
only fuses SwiGLU packing into a W8 down projection when both sides
use W8. The caller supplies the finished artifact.

Each quantized projection stores I32 `weight_packed` [out, in/4],
I64 `weight_shape` [2] containing the original output and input widths,
and BF16 `weight_scale` [out, 1]. Input width must be divisible by four.
The low byte holds the first code. Stored bytes represent signed values
offset by 128. The inspector verifies the original shape contents against
the model and the packed dimensions. The loader removes the bias and
expands scales into FP32 in the existing staging buffers. Both W8 layouts
use the same CUDA kernels. Admission includes the actual BF16 and W8
weight sizes and the expanded row scales. The runtime reports
`compressed-tensors-w8-channel` for this layout. Group quantization,
activation quantization and asymmetric zero points are unsupported.

### Execution paths

* On load the worker rearranges 256-column aligned BF16 matrices in GPU
  memory. The original checkpoint on disk stays intact. A warp reuses its
  weight row across up to eight tokens for small projections.
* Above 16 tokens, compatible input and output widths use Tensor Cores.
  The worker stages FP32 activations as a BF16 value plus a BF16 correction
  and accumulates both products in FP32. Each BF16 block covers 32
  tokens and 64 output channels. Four warps read aligned vectors
  through two alternating shared-memory buffers. An XOR permutation
  distributes the vectors over shared banks. The warps write the FP32
  results directly from registers, preserving the high then low product
  order for each group of 16 input columns. A shared input feeds the grouped
  Q/K/V or gate/up projections. Unaligned shapes use the warp implementation.
  A mixed batch crossing the arithmetic threshold uses separate forwards
  so another prompt cannot change a row's arithmetic path.
* The worker combines optional head normalization with rotation. Warps
  process disjoint subsets of the KV prefix, rescale the partial softmaxes
  to one maximum and merge their sums. With at least 16 tokens, 16-token
  pages, 64- or 128-wide heads and a query-to-KV ratio divisible by four,
  each block shares key and value reads across four adjacent query heads. Different summation orders can
  change numerical results. Verify new checkpoints independently.
* The decoder owns a CUDA graph per one- or two-token width. It captures
  layer launches on the per-thread default stream. Tokens, positions and
  page IDs are refreshed on every invocation. Graphs are destroyed with
  their instance before the fixed pool is released.
* Full-window decode captures final normalization, vocabulary projection
  and per-row argmax in the same graph as the layers. The last MLP releases
  its projection output for use by the vocabulary scores. A graph replay always
  produces scores and winners, so it can safely serve a different mix of
  greedy and sampled requests each time.
* Full-window greedy rows share one device-to-host copy of their 64-bit winners with
  ties resolved by lowest token ID. Rows with nonzero temperature transfer
  their full logits to the seeded sampler.

## Verification

Build the archive using the [quick start](../../README.md#quick-start). Extract
it and set APP to its root. The optional numerical test also needs g++, OpenMP,
nlohmann JSON headers and jq. It checks eight greedy tokens each for six- and eighteen-token prompts
using serial dense FP64 attention and an independent CPU forward. It shares
the checked tensor reader with the worker.

```sh
python3 -m tests.plugins.native_paged_attention  # optional development harness
export MUXRT_CACHE="$HOME/.cache/muxrt/.muxrt-cache"
extensions/dense-cuda/tests/check.sh "$APP" ~/models/Qwen3-0.6B qk-norm
extensions/dense-cuda/tests/check.sh "$APP" ~/models/Qwen3-4B qk-norm
extensions/dense-cuda/tests/check.sh "$APP" ~/models/SmolLM2-135M-Instruct plain
```

See the [hardware replay](../../replays/evidence/native-checkpoint/README.md)
for the original inputs, measured discrepancies and the two-session check.

## Bounded decode turns for final-only requests

Set `input.decode_steps` to an integer from 1 through 8. The default is 1.
For a final-only batch that occupies every active session of this instance,
the native generation runner can execute up to the smallest requested cap
before sending the next receipt. It samples and commits one token at a time.
The same forward, sampler, page table and stop rules apply to each token.

```json
{"input_ids":[9707,11,1879,358,646,1520],"max_new_tokens":65,"decode_steps":4}
```

The first output still ends prefill. With an integer cap, streaming, mixed prefill/decode,
a time budget, a suspended row, or a sibling outside the running batch
limits the turn to one forward. A terminal row or a layer pause ends
the turn for all rows. The worker checks an enabled cooperative handoff
hint between forwards. Set `MUXRT_COOPERATIVE_YIELD=1` on the service
to allow the scheduler to request an early return.

A longer turn can delay competing requests and cancellation. Keep the
default for latency-sensitive workloads. The cap applies to token count,
not wall time. Multi-step receipts report committed tokens and final KV
length. The next phase includes the cap (for example `decode_4`) to keep
cost estimates separate. The batch compatibility key remains `decode`.

### Adaptive decode within a scheduler grant

Set `input.decode_steps` to `"auto"` for final-only work that can share a
time slice. The deployment can set `step_slice_ms`. The scheduler may also
grant a shorter window based on competing deadlines. Without a grant this
mode performs one forward. With a grant, every member of the batch must
opt in to adaptive decode. The same eligibility and handoff checks apply.

After each completed forward the runner measures elapsed time including
sampling and KV commits. It starts another forward only if remaining time
exceeds the slowest step measured in this turn, up to eight steps. The
whole batch shares one start time. A zero grant still allows one progress
attempt. This is a soft budget. Device variability, the first forward and
reply delivery can extend past it. The next phase is `decode_auto`.

An interrupted automatic decode can continue after the pending token
commits if every fragment was timed at the current batch width. The
runner adds the work on that token from previous turns to the cost of
finishing it, then uses the full cost when pricing the next forward.
Waiting between turns contributes nothing. Only this turn's work consumes
the new grant. For a batch the runner takes the largest carried duration
across rows. A second pause with no commit accumulates another fragment.

The scheduler sees `decode_auto_resume` when the saved token has a usable
estimate. The runner rechecks the width at dispatch. A changed width,
missing timing, a nonparticipating sibling or a new handoff keeps the
resume to one forward. Prefill and streaming retain single-step delivery.

## Sharing the GPU during prompt processing

Set `input.prefill_chunk` on a generation request to give other models
more frequent scheduling opportunities. The dense worker accepts integers
from 33 through the plan window (256 or 1,024). Omitting the field
keeps the plan window.
The value applies to this session only. It leaves decode, total context,
reserved memory and the batch token ceiling unchanged.

```json
{"input_ids":[9707,11,1879,358,646,1520],"max_new_tokens":8,"prefill_chunk":64}
```

Each original prompt window is divided into the fewest turns that
respect the cap, with lengths differing by at most one. A 156-token
prompt with cap 64 uses three 52-token turns. A 58-token prompt still
uses one turn. The minimum cap keeps subdivided windows above the scalar
projection threshold of 16. The scheduler may run a waiting speech job
after each turn. Extra turns can increase first-token latency and reduce
throughput. This option does not guarantee a time limit.

## Mixing prefill and decode

Set `input.mix_prefill_decode` to `true` on both requests to let a new
prompt and an ongoing decode share a forward pass. Only full-window
plans accept this option. It caps each opted-in prompt even when running
alone. The worker reports the selected cap in `mixed_chunk` on load.

| Resident layout | Prompt cap |
|---|---:|
| BF16 with all 36 gate layers cached on SM120 | 256 |
| Other full-window BF16 layouts | 128 |
| NVFP4 | 320 |

On the RTX 5060 Ti with Qwen3-4B the full-cache plan processes a
960-token prompt in four 240-token turns. Set `input.prefill_chunk`
to 128 for eight shorter turns when the ongoing stream takes priority.
A smaller explicit cap always wins. Different batch shapes can change
greedy output. Leave the option off for the original execution order.

With another live session, the worker can first report `reserve_pages`
for a multi-turn prompt. No tokens are cached or emitted by this step.
The session owns the reservation until commit or cancellation. The host
uses the existing batch key and work limit. Budgeted steps keep separate
phase keys and layer continuations retain their resume keys.

## Timed prefill

Set a positive `step_slice_ms` on the deployment to request cooperative
time slices. The dispatcher sends a shared grant for opening and resuming
a compatible batch. This also works for single requests. The generation
runner records the tick start once, including when a batch has to run
as two independent forwards. A missing grant leaves the timer disabled.
An expired grant still permits one layer of progress.

On a prefill above 16 total rows, a timed turn synchronizes after each
layer. The decoder uses elapsed time per completed layer to estimate
whether one more fits. This is a soft limit. A layer, final readout
or state save may exceed the grant. The time grant alone does not split short inputs or decode. Smaller grants allow a competing decoder to make more
frequent progress but can delay the incoming prompt's first token.

## Priority handoff

Set `MUXRT_COOPERATIVE_YIELD=1` on the shared service to enable the
[interactive scheduler hint](../../docs/interfaces.md#cooperative-response-to-a-competing-arrival).
It works with the default prompt window or a smaller per-request cap.
Above the scalar threshold, a timed prefill still waits for each nonfinal
layer to complete before estimating the cost of the next one. With only
a cooperative hint, the CUDA backend uses one untimed event per turn.
After submitting a nonfinal layer it waits for the preceding layer, records
the current boundary, then polls. One layer can still be in flight at the
poll. A hint arriving just after a poll can therefore wait for that layer
and the next one. The final layer proceeds to readout without another poll.
State saves follow submitted work on the same stream and finish before
the worker acknowledges suspension. The event is released at turn exit.
Without either feature no polling event is created.

With a yield channel, the BF16 full-window row kernels split decode
into two captured graphs at the layer midpoint by default. Set
`MUXRT_CUDA_GRAPH_SEGMENTS=4` before worker startup to try four
graphs on stacks of at least four layers. The CUDA backend records
each range once per batch width. Each interior boundary synchronizes
the stream before polling. More boundaries reduce the amount of work
between polls and add synchronization overhead. The final graph owns
readout. An all-decode batch can return a token-free `decode_layers`
receipt at any interior boundary, including after resumption.
The session saves the FP32 residual and next layer's normalized BF16
input in its existing continuation slot. A unique batch key groups only
siblings of that interruption. After cancellation or reordering, each
survivor restores its own row and continues with the next graph for
the current width. Other execution paths keep single-graph decode.

`MUXRT_CUDA_GRAPH_SEGMENTS=auto` is an experimental option with the same
four boundaries (including the end) and the same resume positions. Each
batch width tracks its own host elapsed time to the midpoint. First captures
and resumed turns do not update the estimate. The first sample initializes
the estimate. Each next sample contributes one eighth and is clipped to
twice the preceding estimate. If the estimate exceeds 2 ms and this width
has yielded within 128 ms, the worker waits for the stream at all three
interior boundaries. Otherwise it waits only at the midpoint and checks
for hints immediately after enqueuing the first and third segments.
Any hint detected early still requires stream completion before saving.
The final graph must run on the same stream. A late hint can miss an
early check and wait for the next boundary. These thresholds are trial
settings, not a response time guarantee. This setting is independent
of the number of tokens allowed in a scheduler turn.

At either suspension point the session keeps its pending KV append
and its FP32 hidden rows. The full-window plan reserves one slot per
session outside the current turn and readout buffers.
The session owns the slot until completion or cancellation and can reuse
it across repeated pauses. Smaller plans still use a private host copy.
Resumption rebuilds page coordinates and restores the activation before the next
layer. Neither KV length nor sampling advances until the full window
finishes. Cancellation releases the pending pages and the saved rows.
This mechanism stays inside a live instance and cannot evict the worker.

When full-window projections pause two prompts together, the decoder
offers the same continuation key and each prompt's pending token count.
The scheduler can resume them together, even for unequal lengths. Each
pause gets a new key. A surviving request can also resume alone after
its partner is cancelled. Other projection paths resume individually.

## CUDA upload test

From the repository root, with the CUDA toolkit and nlohmann/json available,
run the multi-chunk pitched copy, tile layout and truncated input checks.

```sh
work=$(mktemp -d)
nvcc -std=c++17 --default-stream per-thread -O3 -arch=compute_80 -code=compute_80 \
  -Isrc/plugins/devices/cuda/native/include -Isrc/platform/native/include \
  extensions/dense-cuda/tests/upload.cu -o "$work/upload-test"
"$work/upload-test" "$work/input.bin"
```

### Partial BF16 row caches

On SM120 the full-reduction row-cache profiles advertise intermediate
layouts from half the layer count up to one layer below the full cache.
Qwen3-0.6B offers 14 through 27 and SmolLM2-1.7B offers 12 through 23.
The full cache remains the regular offer. On untuned plans the host can
spend remaining capacity on the intermediate layouts after the other
models' regular upgrades. The half-depth floor is a conservative policy
for these profiles. At shallow depths the uncached work may outweigh
the benefit. Reimport after updating the worker.

The plugin reserves and encodes all four projection groups for the
first N layers. In a partial layout, the remaining layers decode from
the original BF16 weights using the same lane count, FP32 accumulation
and shuffle order as the cached kernels. This also applies to an
explicit partial `bf16_pair_layers` on these full-reduction profiles.
On SM120 the zero-cache plan also uses this reduction for independent
decode rows. Switching between raw and single-copy storage could
otherwise change generated tokens even when all weight bits match.
This can cost throughput on the uncached path. Causal prefill still
uses its original projection dispatch. Calibration still checks
outputs. Mixed traffic can have different chunk boundaries, so test
the intended workload before pinning a layout.

### Optional paired BF16 projection cache

For the full-window BF16 Qwen3-4B profile on SM120 with cuBLAS, the
installed qk-norm plugin descriptor defaults to automatic selection.
Inspection emits the base budget and regular gate caches for half
and all of the decoder layers (18 and 36 on Qwen3-4B). With full BF16
reductions it also marks every intervening depth, including those below
half, as an intermediate offer. The host allocates these layers only
from memory left after regular upgrades on uncalibrated plans. Each
cost comes from inspecting the actual allocation at that depth.
Calibration tests at most one additional depth, the largest fitting
offer if it falls between regular tiers. A tuned plan can then select
only measured layouts. Reimport the checkpoint with the updated worker
and use a host with intermediate layout support.
A package author can set `"bf16_gate_cache_layers": [16, 18, 36]` in
the descriptor before import to expose another choice to the planner.
The nonempty list replaces all default gate depths, including intermediate
offers. Every depth in the list is a regular tier. Use strictly
increasing positive integers up to the decoder depth. A final depth
below the layer count also suppresses the full projection cache.
Do not combine this option with `bf16_pair_layers`. Profiles that
only offer row caches or NVFP4 tiles retain their own layout choices.

The 16-layer layout frees 144 MiB relative to the
18-layer layout. Full reduction permits a full projection cache.
The host requires SM120 and available capacity. With no offer selected
the original allocation is unchanged.
The worker never expands its grant at runtime.

To pin a layout before importing, set `"bf16_pair_layers": 36` or
another integer from 1 to 36 to cache the first N layers. Use
`"bf16_pair_layers": "off"` for the base layout alone. A pinned cache
counts toward the required base budget and requires SM120. Other
profiles including NVFP4 ignore this setting.

The cache trades VRAM for less weight traffic at both decode widths.
Each layer costs 194,560 tiles × 388 bytes, about 72 MiB. All 36 cost
2,591.72 MiB. The checkpoint and original GEMM layout remain intact.
Each tile stores three words per lane and one warp flag. When all
exponents fit, those words encode the original BF16 values exactly.
Otherwise the warp takes its fourth word from the original matrix.
Both decode graphs read the same allocation. For a single row the warp
keeps the original vector kernel's 16 FP32 accumulation streams per row
and reduces columns at distances 8, 4, 2, 1.

For full BF16 reductions on SM120 the wide grouped-query plan shares
each projection traversal across two to four independent decode rows.
The raw and cached paths use the same FP32 lane assignments, fold order
and eight-way attention split. Each layer checks its own gate cache
before launching a cached product. A partially cached plan uses the
original weights for the other layers. This keeps the reduction order
stable when memory availability changes. Raw projections use 128-thread
blocks with four-way loop unrolling for 16-lane rows. Causal prompt
spans and compact final projections keep their own dispatch. With the
legacy reduced policy a cached two-row gate uses tensor core instructions.

A causal prefill with 2 to 16 total input rows also reads the cache
on layers that have it. When inspection selects full reductions, this extends
through 32 total rows. Each warp decodes one 16 by 16 weight tile and
applies it to up to four groups of eight activation rows. Stores skip
unused rows. The original span attention still enforces dependencies
within each request. A single request of length two and two independent
one-token requests therefore keep distinct attention paths.

On SM120 the gate/up projection matched cuBLAS for each tested width
from 2 through 16. At 17 through 20 rows the default cuBLAS reduction
differed. The 17 through 32 row extension matched full-reduction cuBLAS
on the tested Qwen3-4B weights. Larger prefills, compact terminal replays
and layers without a cache keep the existing GEMM. The optimization
needs no additional allocation.

For a separate local profile, build from the repository root with the
CUDA toolkit and cuBLAS headers available. Select the profile only for
the new import.

```sh
sh extensions/dense-cuda/build.sh build/pair-plugins
cp replays/evidence/agent-mix/bf16-pair-cache/plugin.json build/pair-plugins/qk-norm/
MUXRT_MODEL_PLUGINS="$PWD/build/pair-plugins" muxrt import "$BF" paired-model
muxrt run paired-model/deploy.json
```

Use grouped requests to exercise two-row decode. Run
`python3 -m tests.plugins.native_pair_cache build/pair-plugins/qk-norm/worker "$BF" "$FP"`
to verify memory accounting with both checkpoint directories.

### Optional NVFP4 projection layouts

The Qwen3-4B NVFP4 worker built with CUDA 13, cuBLASLt and the
`compute_120f` image offers four SM120 layouts. For two 1024-token sessions the host accounts for
the base 4,323 MiB resident plan and the existing work and runtime
grants before selecting any additional storage.

| Layout | Cached projections | Total resident MiB |
|---|---|---:|
| Base | None | 4,323 |
| `fp4-qkv` | Q, K and V | 4,627 |
| `fp4-qkv-striped` | Q, K, V, attention output and down | 5,310 |
| `fp4-qkv-gate` | Q, K, V, gate and up | 5,589 |
| `fp4-all` | Q, K, V, gate, up, attention output and down | 6,272 |

The CUDA plugin packs a second view of each selected matrix at load.
One warp consumes a 16 by 64 tile with 512 bytes of unchanged FP4 codes
and 64 bytes of unchanged group scales. The kernel assigns one activation
row to each of the eight columns of a block-scaled matrix instruction.
One or two rows repeat across columns. For three through seven rows,
unused columns repeat the last row. Only active outputs are stored.
QKV and gate/up reuse cached views for decode and short prefill.
Both `fp4-qkv-striped` and `fp4-all` cache attention output and down for decode only. Attention output and
down have 2560 output channels and longer input reductions. Each group
of 32 consecutive warps reads adjacent tiles at the same reduction step.
The warp still accumulates its own 16 output channels in the same order.
For four 1024-token sessions, this raises the resident grant from 5897
to 6580 MiB. The resolver retains smaller options under memory pressure.

Larger products and projections without a cached view use cuBLASLt.
The checkpoint and its quantization parameters remain unchanged.

The layout was checked against the operand mapping in CUTLASS 4.5.0
`cute/atom/mma_traits_sm120.hpp` and the SM120 block-scaled instruction
form in `cute/arch/mma_sm120.hpp`. The worker builds without CUTLASS.
Run `python3 -m tests.plugins.native_paged_attention` to compare the
resulting BF16 projection bits to cuBLASLt at all eight widths on SM120.

## Optional live KV swap on CUDA

The default fixed-memory deployment stays resident. To enable swapping in a
resolved elastic plan, omit `fixed_memory`, set `options.kv_swap_mib` to a
positive multiple of 16 and add that much to `resident_mib["cpu:0"]` above
the package's 384 MiB host reservation. Keep the original GPU resident charge
and workspace. The KV byte count must be a multiple of 16 MiB and cover
the swap capacity. The worker requires Linux CUDA virtual memory support and
enough page-locked host memory. Invalid configurations fail at load.

The CUDA plugin reserves a contiguous virtual range. Each 16 MiB segment
can be copied to the preallocated CPU buffer and unmapped at a safe point.
The reservation and captured addresses survive. Weights and execution
buffers remain on the device. The shared arena covers every session, so
all generation rows return `cache_wait` until every displaced segment
has been restored. Partial grants accumulate without enabling inference.
The device pool reports `restore_before_step` for admission planning.

Set `evict_idle_fixed` to true when a competing fixed instance must give
back its grant after serving. With permanent fixed grants, the scheduler
defers an incompatible cold start until the active session completes.
The comparison in `replays/benchmarks/native_stock/live_kv.py` exercises
both policies and checks the results against fixed-memory controls.

### Per-session KV backing

Set `options.kv_swap_scope` to `session` on an elastic swap plan to
partition the page pool into equal ranges. The default scope is `instance`.
In session mode the segment size is one session's K or V stripe per layer.
It replaces the 16 MiB alignment above. Context must contain whole pages,
a stripe must contain whole MiB and CUDA allocation granules, and the host
reservation for swap must contain whole stripes.

On the first trim, idle slots precede active slots in least-recently-used
order. That ordering stays fixed until the debt is repaid. Grants restore
stripes in reverse order. A session can run once its entire range is mapped.
Opening a request prefers a free mapped slot. Cancellation releases the
slot but does not change the outstanding debt. Admission remains conservative
when a fixed competitor could prevent restoration.

Run `python extensions/dense-cuda/tests/kv_swap.py CATALOG WORKER` with
four-session fixed plans to check both scopes, partial grants and cancellation.
