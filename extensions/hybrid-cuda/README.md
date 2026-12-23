# Native hybrid text decoder

For tested checkpoint names and current deployment instructions, see the [decoder guide](../../docs/graph-runtime.md). This reference also covers experimental layouts.

The installed `hybrid` profile accepts the dense Qwen3.5 text subgraph
with tied embeddings, grouped or equal linear attention heads, gated
full attention, fixed partial rotary tables and BF16 projections. The
adapter reads only the language tensors from standard SafeTensors files
and checks their metadata before allocation. Other architectures use
their own installed profiles. No model source is executed.

For linear attention, each query and key pair serves a contiguous group
of value heads. The value head count must be a positive multiple of the
key head count. Projection weights and convolution history keep the
original channel count. Only the filtered rows are expanded for the scan.
Each value head has independent controls and FP32 recurrent state. An
incomplete tile retains the expanded rows in the owning session. With
one value head per key the worker skips expansion and its scratch buffer.

`checkpoint.hpp` maps named tensors to layer roles, computes workspace
and persistent storage, and publishes the state groups. The existing
generation scheduler owns token order, page leases, sampling and stop
conditions. Each live request leases one full-context page. The same
slot selects BF16 KV, FP32 matrix state and BF16 convolution history.
The import sets the maximum slot count. A deployment can lower this count.
The worker sizes its KV pages, recurrent state, partial blocks and replay
tables for the bound count. The fixed pool reserves all bound slots at load.
Weights and shared scratch remain in the resident estimate.
The first token resets the fixed-size histories. Attention only reads
the committed prefix and the current causal portion of the page.
Releasing a session returns the lease. No cross-request reuse is enabled.

The worker caches up to four prefill CUDA graphs across requests. Only
single-window greedy prompts with at least two tokens qualify. Slot,
length and log-probability mode form the key. A second observation in
the last eight eligible requests can fill a free entry or replace one
idle for 32 requests. With two prior observations in that window, the
least recently used graph can be replaced after eight idle requests.
The graph replays the operations with new token IDs and fresh state.

`worker.cu` runs the ordered block plan with a shared scratch buffer.
Up to two sessions by default can share a scheduling turn. Their rows
execute serially on the CUDA stream. This baseline uses a maximum 512-token
prefill window, defaults to 2048 context tokens, and caps context at the
smaller of 8192 and the model limit. For greedy decoding the GPU selects the winning ID.
Other sampling policies still receive the full vocabulary. The fixed pool
reserves prompt scratch and per-head controls when loading the plan.

## Projection policy for single rows and partial tiles

The CUDA worker reads device capability once when the instance starts.
On SM120 it streams weights for a single activation row with an input
width divisible by 256 and an output width divisible by four. Each warp
loads eight stripes before consuming them in the original FP32 FMA order.
The output stays BF16. The plan needs no repacked weights, extra workspace
or model identifiers. When a scheduling grant splits a matrix tile,
one warp now shares each eight-column weight fragment across up to
16 rows. Only live rows and columns write results. This keeps the
complete tile's accumulation order without padding the KV cache.

For six through fifteen leftover rows on SM120, a warp computes four
rows and two columns together when the input width is divisible by 256
and the output width is divisible by eight with at least 1,024 columns.
This reuses both inputs and weights in registers. Each result retains
its own accumulator and the same warp reduction as a single row.

Other shapes and devices retain the existing projection path. Run
`check-tiles.cu` to check bitwise equality against the scalar schedule,
including incomplete stripe and output groups.

### Offline matrix-tail evaluation

Build a separate worker with `bash extensions/hybrid-cuda/build.sh OUTPUT --matrix-tails`.
This option applies matrix accumulation to the final incomplete projection
tile of every multi-token prefill window. It keeps the classifier and
single-token decode path unchanged. With full-reduction cuBLAS available,
a projection with at least 16 rows and a multiple of 16 output columns
can process all live rows in one GEMM, including the packed gate and up
projection. Shorter grants use explicit matrix fragments without padding.
The original window selects the
policy even if a scheduler grant contains just one row. The compiled
worker applies to both checkpoint formats and every model it loads.
Use independent deployments for comparisons. Verify the choice on the
full quality panel before deployment because changing the accumulation
order can change generated IDs. The standard build keeps scalar tails.

### Checkpoint-selected projection order

AxonMill sets `prefill_tail` on each ordered block of a gated-blocks
checkpoint. Choose `scalar` or `matrix` to apply one reduction to both
stages. Choose `ffn-matrix` for matrix tails only on feed-forward
projections or `mixer-matrix` only on attention and recurrent projections.
The other stage keeps scalar tails. This choice never changes single-token
decode. All blocks must declare a value or all must omit it. Explicit
settings override the build default.
The worker advertises the ordered list as `options.prefill_tails`
in the resolved deployment and rejects a mismatch on load.

Plans are fixed for the lifetime of a decoder, including its captured
graphs. Raw checkpoint imports and unannotated block checkpoints keep
the build default. Older workers reject annotated blocks. Reimport after
changing a policy. Run the following check without modifying the checkpoint.

```sh
bash extensions/hybrid-cuda/check-tail-policy.sh PLUGINS/gated-blocks/worker CHECKPOINT
```

### Graph rounding

A gated-blocks checkpoint can specify `"rounding": "graph"` on every
block. This preserves the intermediate BF16 sigmoid and normalized
values in the recurrent path and the BF16 inputs, factors and products
in rotary encoding. Rotary frequencies use a scaled positive exponent
and reciprocal. The setting applies to prefill, partial grants and decode.
It does not select a projection schedule or change the recurrent state dtype.

Inspection advertises `options.rounding`. The worker rejects mixed,
unknown and mismatched declarations before loading the decoder.
Omitting the field preserves existing device and build defaults.

To compare the two frequency paths, compile `check-rotary.cu` without
trial flags and run it with and without `--graph-rounding`. Pass each
binary output to AxonMill's rotary replay tool. The unit-pair test
covers frequencies only. Evaluate end-to-end answers separately.

### Optional resident views

The hybrid and gated-blocks workers advertise an ordered list of
`muxrt_resident_layouts` on import. The Rust host selects from these offers
using the physical memory budget shared by all plans and the device's
SM120 capability. Each tier adds whole layers. Without an extra grant,
layer projections read the original matrices. Reimport an older deployment
to get the new layering and worker together.

On SM120, the tied embedding and classifier share one allocation. The
worker scans the tensor in 4 MiB chunks on the CPU before allocating GPU
memory. It counts the extra 32 words needed for each tile whose magnitudes
span more than 11 bits. If the encoded tensor is smaller, the worker uses
idle token scratch to encode it into exactly that space. A spill beyond
the inspected capacity aborts loading. Otherwise, when encoding saves no
space or the shape or device is unsupported, the worker loads raw BF16.
Import and loading each scan the vocabulary, which can increase startup
time. The portable base still budgets raw storage. SM120 layer offers
subtract the number of whole MiB saved by the vocabulary. The host requires
a positive increment, so the largest view that fits within the base plus
1 MiB becomes the first offer. At the exact base budget all optional views
remain off. Reimport to refresh the offers. Existing layout IDs still select
the same matrices.

Each optional layer view retains the original BF16 weights for prefill and adds 97
32-bit words per 256 weights. Encodable tiles store signs and offsets
from the smallest magnitude bit pattern. If the range exceeds 11 bits,
the last two stripes are read directly from the original BF16 allocation.
There is no change to precision, checkpoint bytes or the reduction order.
The worker creates the views once at load time, before capturing graphs.

Run `muxrt resolve deploy.json` to inspect the selected
`plans[].options.muxrt_resident_layout` and resident charge. To reserve
space for other workloads, cap the pool in the deployment's
`memory_limits_mib` map using its physical domain name. An explicitly
selected view cannot shrink during a running session.

On an idle SM120 system, test the base path, first view and full view
from the repository root with a single checkpoint and the saved timing
prompts. The test needs enough free memory for the full view.

```sh
bash extensions/hybrid-cuda/check-view-budgets.sh "$HOST" "$CHECKPOINT" \
    replays/evidence/graph-checkpoint/hyperflare-baseline/samples.json
nvcc -std=c++17 -O3 -arch=sm_120 -DMUXRT_ALIGNED_PREFILL \
    -Isrc/platform/native/include -Isrc/plugins/llm/execution/native/include \
    -Isrc/plugins/devices/cuda/native/include extensions/hybrid-cuda/check-views.cu \
    -ldl -o "$TMPDIR/check-views"
"$TMPDIR/check-views" "$CHECKPOINT" extensions/hybrid-cuda/plugin.json
```

## Prompt replay

For fresh greedy prompts, the worker can replay a CUDA graph for the
entire prefill. The key includes the session slot, exact row count and
whether the caller wants a log probability. The first matching request
runs normally. A second match in the previous eight eligible requests
can trigger recording. Each worker keeps up to four graphs and replaces
the least recently used one only after 32 requests without a hit on it.
Recording has a one-time cost. This policy does not pad rows or replay
continuations, partial prompts or sampling requests.

Each replay uploads the new IDs into the inactive logits buffer before
embedding lookup. The classifier overwrites that buffer at the end.
Small vocabularies without enough space, single tokens and operand
diagnostics use the existing paths. Graphs never own model state.

From the repository root, set HOST to the installed chat binary, MODEL to
the original checkpoint and CUDA_HOME to the toolkit root. Use a host built
with native-chat and keep the native GPU probe next to it.

```sh
extensions/hybrid-cuda/build.sh "$(dirname "$HOST")/../plugins"
"$HOST" chat "$MODEL" 'What is the capital of France?' 16
extensions/hybrid-cuda/check.sh "$HOST" "$MODEL" replays/evidence/graph-checkpoint/hyperflare-baseline/samples.json
bash extensions/hybrid-cuda/check-capacity.sh "$HOST" "$MODEL" replays/evidence/graph-checkpoint/hyperflare-baseline/samples.json
extensions/hybrid-cuda/check-replay.sh "$HOST" "$MODEL" replays/evidence/graph-checkpoint/hyperflare-baseline/samples.json
```

The check compares two live slots against serial requests, changes the
prefill boundary, then regenerates each prediction from its full prefix.
The replay test compares two simultaneous slots and alternating score
requests with fresh processes on distinct prompts of the same length.
See the [native measurements](../../replays/evidence/graph-checkpoint/native-hybrid/).

When the SDK has cuBLAS headers (optionally set MUXRT_CUBLAS_ROOT),
the worker can use the shared CUDA BF16 GEMM provider for complete
16-row tiles. It resolves cuBLAS 13 at runtime and requires full FP32
reductions with no split workspace. Incomplete tiles and single-token
steps keep their original accumulation order. Builds without headers
and installations without the required symbols use the built-in tiles.
The decoder owns the handle, and loading errors after selection fail
the request instead of changing implementations during execution.

A greedy one-token continuation lazily captures a CUDA graph for the
leased slot. Only the current ID and position cross into the graph.
The KV append offset and attention length are read on device on each
replay. Each slot binds its own histories and matrix states. Rows run
serially, so the input buffer and temporary projections can be shared.
A new prefix at position zero always takes the reset path. Partial prompts and
full-logit sampling retain direct launches. Run check.sh to compare
changing positions and reused slots against full-prefix recomputation.

On SM120 a captured prefill whose working set exceeds L2 gives cache
priority to the temporary storage shared by the mixer and feed-forward
projections. The window starts after the three hidden buffers when it
fits and shifts toward the start to stay inside the active allocation.
Decode graphs and smaller prompts keep their original cache policy.

## Compiled block input

The gated-blocks profile accepts muxrt_blocks_v1. Its config.json
specifies dimensions, tied embedding and final norm bindings, and an
ordered blocks array. Each block declares input and post normalization,
gate/up/down projections and either delta or gqa mixer bindings. Values
are tensor names, never executable code. The loader rejects unknown
block kinds, missing or extra roles, duplicate bindings and incompatible
tensor shapes. Both profiles share a single worker binary and state
allocator. The compiled format does not consult the original checkpoint.
Its chat template uses the same delimiters as the raw profile.

Generate trusted inputs with AxonMill 567132e (docs/hybrid.md).
PT and ONNX below are compiled directories. Neither requires the offline
optimizer or the original graph at inference time.

```sh
extensions/hybrid-cuda/build.sh "$(dirname "$HOST")/../plugins"
extensions/hybrid-cuda/check-graphs.sh "$HOST" "$PT" "$ONNX" \
  replays/evidence/graph-checkpoint/hyperflare-baseline/samples.json \
  replays/evidence/graph-checkpoint/native-hybrid/replay/unpacked.json
```

The CUDA pool is sealed after loading. All persistent state and token
scratch must be allocated before readiness. Greedy single-token replay
reuses the unused prompt tail for attention scores when it fits. It
distributes the key scan across positions and value reads across columns
while retaining the original order of reductions. Multi-token prompts
and shapes without sufficient space use block-local scores. Neither
path allocates private-pool memory during generation.

For prompt processing the worker inspects the device once at startup.
The wider scan groups four adjacent value columns only if its grid
still has at least two blocks per SM. Attention groups eight adjacent
queries when there are enough blocks to cover one device wave and the
score rows fit the shared-memory budget. The same code processes one
row on smaller or irregular grids. Each query normalizes its own causal
prefix and reads values in order. No execution choice uses the model
name, benchmark prompt or predicted token.

For bitwise schedule checks on a CUDA development machine, build
`nvcc -O3 -std=c++17 -arch=native extensions/hybrid-cuda/check-tiles.cu -o "$TMPDIR/check-tiles"`
and run the executable. It compares causal attention with grouped and
independent queries, plus reset and resumed state updates at three key
widths. Full prompt and answer replays remain separate.

### Projection plans

When both CUDA BLAS headers are present the worker can select a cuBLASLt
plan per output width, live GEMM row count and reduction width. Views
must have 256-byte aligned addresses. The search
permits a wider set of algorithms, then rejects any result that needs
scratch. Split reductions are disabled. A missing optional library,
unsupported shape or unaligned view falls back to the original projection.
An error after submitting the selected operation fails the request.
The worker owns layouts for its lifetime and binds fresh addresses at
each call. The shared loader does not require a link-time BLAS dependency.

Run the following from the repository root on a CUDA 13 test host with
the optional BLAS package installed. It compares 208 shapes at two base
offsets, checks the unaligned fallback and exits 2 if no partial tile ran
via Lt. For partial tiles it also compares the unsplit projection with
a complete-tile GEMM followed by the fragment reduction.

```sh
nvcc -O3 -std=c++17 --default-stream per-thread -arch=native \
    -Isrc/plugins/devices/cuda/native/include -I"$MUXRT_CUBLAS_ROOT/include" \
    extensions/hybrid-cuda/check-projections.cu -ldl -o "$TMPDIR/check-projections"
"$TMPDIR/check-projections"
```

### Projection groups

The worker loads sibling matrices into disjoint views of one allocation
per group, directly from the checkpoint. State inputs, gated feed-forward
inputs and attention Q/K/V can each share one matrix-vector launch when
both their weights and their destinations are contiguous. The decode
graph stages Q/K/V before appending K/V to the selected slot. Initial
attention writes directly to cache and keeps separate projections.
For at least 16 input rows and a multiple of 16 recurrent heads, the
worker projects both adjacent control matrices together. Each row stores
the first control followed by the second. The scan still consumes one
float4 per head.

When a projection group contains a width that is not a multiple of 16,
its remaining rows use a BF16 matrix multiply with FP32 accumulation.
The worker makes this decision before concatenating decode projections.
One warp computes up to eight output columns, filling unused lanes with
the final valid column and storing only the requested results. This keeps
the same reduction order as the full native tile across odd-width packing.
The hidden dimension is always a multiple of 16. No extra cache or
persistent padding is required.

For the largest prefix of complete 16-row groups the feed-forward layer
can use one GEMM for adjacent gate and up weights. The activation reads
both vectors from each output row and writes a compact matrix in unused
mixer scratch.
The SiLU result is still rounded to BF16 before multiplication. The
worker keeps separate projections for the remaining rows, disjoint weights
or insufficient scratch. No extra device allocation is required.

Four-tap causal filters can reuse input samples across four consecutive
rows if the chunk length is divisible by four. Each row accumulates taps
in order before rounding to BF16. History is published after the last
read, as on the general path. Neither change needs additional storage.

Run `check.sh HOST CHECKPOINT PANEL` to exercise two live slots, chunk
boundaries and full-prefix recomputation, including a one-token start
followed by seven captured steps below the GEMM threshold.

### Final block output demand

Each prefill chunk advances all persistent state. When no logits are
requested, the final block stops after updating its history and state or
writing its rotated keys and values. A complete final projection tile
keeps its matrix reduction. For a partial tile on SM120 with a scalar
feed-forward plan, only the last row goes through the feed-forward
network. The other rows still update KV or recurrent state. Matrix
remainders and other devices keep the trailing row group.
Earlier blocks still produce every row. The cache offset remains the
original chunk position even when the query suffix starts later. Select
the batched attention path from the full window before trimming the query
rows so the suffix keeps the same intermediate precision.

Run `check-tail.sh BASE_HOST NEW_HOST BLOCK_CHECKPOINT PANEL` against a
full-row build and a candidate with identical BLAS availability. The
script moves each block kind to the end in a temporary plan, then compares
eight greedy IDs and their scores at 20 lengths and two chunk sizes. This synthetic
order checks execution semantics only. Pass the quality panel as a fifth
argument to also compare the original graph in both request orders.

### Optional greedy token scores

Set `input.return_logprobs` to true with greedy generation to receive
`delta.token_logprob` and a final `token_logprobs` array aligned with
`token_ids`. The score is the natural log probability of the winning ID
under the original vocabulary logits, without temperature scaling or
truncation. Unsupported plans using the updated generation runner and
non-greedy requests reject this option. Check for the output fields when
talking to older binaries.

Each session slot has separate lazy graphs for ID-only and scored
decode. One step reads the selected score back with the ID. The worker
shares 256 FP32 partial sums across serialized rows and never transfers
the whole vocabulary for scoring. Run the numerical regression from the
repository root on a CUDA test host.

```sh
nvcc -std=c++17 -O3 -arch=native -Isrc/plugins/devices/cuda/native/include \
  extensions/hybrid-cuda/check-scores.cu -o "$TMPDIR/check-scores"
"$TMPDIR/check-scores"
```

### Long prompt attention

The CUDA worker batches the two attention products over the larger of the
KV head and query group axes. Keys and values stay in the slot cache.
Only the live rows are queried. Scores use the remaining prompt arena,
with one warp applying the causal mask and FP32 softmax per query.
The ordinary path requires at least 256 rows before last-block trimming,
room for a padded KV panel and at least one 16-row query slice, sufficient
shared memory and the optional cuBLAS strided batch API with FP32 reduction.
Smaller windows retain the tiled path. Decode keeps its own schedule.

On SM120, a full first window of 512 queries with at least eight heads
of width 256 uses two 256-row slices when the entire matrix fits.
The first slice reads only the first 256 keys and values. The second
reads the complete prefix. This skips a quarter of the score and value
products and halves peak score storage without changing the reserved
arena. Resumed windows, trimmed last blocks and smaller memory grants
keep the existing schedule.

When the full score matrix exceeds the arena, the worker
can grant smaller query slices from the space left after reserving
the full output. Each slice reuses the same score storage on one stream.
The grant accounts for all heads and the longest KV prefix rounded up to
16 rows. It requires room for at least 16 query rows and never increases
the pool or committed sequence length. Within the current slot, the
worker clears at most 15 uncommitted KV rows before reading a padded
panel. Causal masking still uses the true end of each query. If the slot
or shared memory cannot accommodate padding, the tiled path runs instead.

The test uses dyadic inputs to isolate layout and prefix errors. Reordering
FP32 reductions can change BF16 results on real inputs, so run both graph
replays and the paired quality panel as well.

```sh
nvcc -O3 --default-stream per-thread -arch=native -std=c++17 \
  -Isrc/plugins/devices/cuda/native/include -I"$MUXRT_CUBLAS_ROOT/include" \
  -DMUXRT_HYBRID_CUBLAS extensions/hybrid-cuda/check-tiles.cu -ldl \
  -o "$TMPDIR/check-batch"
"$TMPDIR/check-batch"
```

### Decode cache reads

Each CUDA block loads up to 256 visible positions for 32 value columns
into 33 KiB of shared memory. Eight warps cooperate on the reads. The
first warp applies the probabilities in prefix order, including the
partial last strip. The persistent KV layout and graph bindings do not
change. The worker asks CUDA to yield the host thread during device
waits so that other threads sharing its CPU can run.

The check-tiles command above also compares incremental decode with a
single causal reference for 27 prefix and head layouts, including partial
warps, padding after the active prefix, and 255/256/257 positions.

### Prefill state layout

For aligned windows of at least 32 rows with key width 64, 128 or 256,
the worker can use four independent eight-lane groups per warp. A group
owns adjacent columns of a head. The filter writes query and key values
in transposed 8 by 8 tiles in the existing scratch arena. Control
normalization reads the logical order. The scan loads eight contiguous
BF16 elements and preserves the original 32-lane FP32 sum by folding
the two largest shuffle distances in registers.

The worker checks alignment, full column groups and at least one block
per SM. Other shapes and decode use the previous schedule. Both layouts
write the same state and history, so a session may switch between them.
The check-tiles test compares controls, output rows and all FP32 state
elements on reset and resume across 12 layouts.

### Independent prefill work

On devices supporting concurrent kernels, the worker can launch the filter
and recurrent scan on a second stream while the original stream projects
the gate. This requires CUDA BLAS, paired controls, at least 128 rows and
a live output. A start event protects the shared inputs and a completion
event orders the gated normalization before scratch reuse. There is no
second weight copy. Short requests and captured decode stay on one stream.

Compile check-parallel.cu with nvcc and C++17 to exercise repeated joins
and exceptions on either branch. It returns 77 when concurrent kernels
are unavailable. Use check-tail.sh with a serial and a parallel host for
end-to-end comparisons across row counts and both final block kinds.

## Isolate numerical differences

From the repository root with the CUDA build environment configured, run

```sh
extensions/hybrid-cuda/check-operands.sh HOST BLOCK_CHECKPOINT PANEL NEW_PRIVATE_DIR
```

Use the frozen timing panel under replays/evidence/graph-checkpoint/hyperflare-baseline.
The script builds a separate diagnostic worker, checks the selected ID
against the installed program and writes four private operand files for
AxonMill hybrid_replay. Delete them after offline analysis. Each record is
a little-endian uint64 triple (role, rows, columns) and row-major BF16
values. Roles 1–2 hold the residual and input norm. Delta uses 3 (QKV),
4 or 5 (paired or consecutive controls), 6 (gate projection), and 7
(mixer output). GQA records the live query and gate (15), full key (16)
and full value (17) before rotary embedding, then the mixer output (8).
Use an AxonMill hybrid_replay version that supports these records.
Common roles 9–12 hold the
projected branch, post norm, gated activation and down projection.
Roles 13–14 hold the final normalized row and logits.

Only an explicit MUXRT_CAPTURE_OPERANDS build reads MUXRT_OPERANDS.
Capture requires one complete prefill with a fresh file per request.
Synchronous device copies invalidate timing results. Keep these builds
out of runtime archives.

In the same diagnostic build, set MUXRT_RESIDUALS to a fresh private path
instead of MUXRT_OPERANDS to trace one greedy sequence across windows.
Each segment starts with three little-endian uint64 values holding the
starting position, row count and a 0/1 logits flag. It contains one role 1
record per block and a role 14 record if the flag is set. The one-row
decode path runs directly so synchronous copies stay outside CUDA graphs.
Check every ID and log probability against a normal worker before using
the trace with AxonMill hybrid_replay --sequence-steps. Delete raw files
after replay.

## Compare final positions across prompts

A worker compiled with MUXRT_CAPTURE_OPERANDS also accepts
`MUXRT_LAST_ROWS=/absolute/path/to/new-file`. Use one session and one
generated token per prompt. Do not set MUXRT_OPERANDS or MUXRT_RESIDUALS
at the same time. This diagnostic build disables prefill graph capture.
Use a private directory. The trace includes prompt IDs and activations.

Each grant starts with three little-endian uint64 fields (start position,
row count, produces logits) followed by one little-endian int32 ID per row.
Only a grant producing logits includes activation records. These follow
the operand format above, with one row for roles 1, 2, 9, 10 and 12 per
block in execution order and one final role 13. Each new prompt starts
at position zero. Validate the generated tokens and scores against the
ordinary worker before comparing with AxonMill last_rows. Remove traces
after analysis.

## Prefill window boundaries

Both builds select the projection and attention schedules from the original
window. A request may cap prefill work without changing the reduction used
for a full 16-row matrix tile. The scheduler aligns intermediate cuts to
16 rows when possible. A smaller cap can split a tile but cannot cross its
end. The projection uses the full tile's reduction on these fragments.
The default build keeps the original scalar tail. Extra turns may be
needed to respect the cap.
The attention schedule reserves space for the original window while reading
only committed and newly granted positions. Neither choice requires a
blocked recurrent state.

For widths up to 2048, residual RMS normalization uses pairwise FP32
accumulation across eight warps after rounding the residual to BF16. The
initial normalization uses that tree only for windows of at most 16 rows.
Splitting a longer prompt into single rows still uses the long reduction.
The mean rounds the FP32 reciprocal before multiplying the sum of squares,
then adds epsilon in a separate operation.

For at least 128 rows with widths in (2048, 4096] divisible by 256 and
16-byte aligned buffers, four warps stage the rounded residual in 8 KiB
of shared memory. Warp zero sums the same columns in the same order as
the single-warp path. Other wide rows retain the previous schedule.

## Aligned SM120 prefill

With cuBLAS headers, the standard build includes the blocked recurrence
when nvcc can emit SM120 code, either in the default multi-architecture
package or with `MUXRT_HYBRID_ARCH=sm_120`. The worker enables it only
on compute capability 12.0 with a full-reduction cuBLAS backend. The
original window must be a multiple of 16, both head widths must be 128,
the convolution must have enough rows and the block records must fit
in scratch. Other devices, backends and windows use the ordered scan.
Splitting a grant does not change this choice.

Compatible deployments reserve two extra state groups for filtered rows
and FP32 controls per layer and slot. Reimport with the new worker to
get the matching state layout. A partial grant updates convolution
history once and commits the matrix state only at a tile boundary.
Use the fragment and window checks below on a two-slot deployment.

## Experimental BF16 prefill

From the repository root, run
`bash extensions/hybrid-cuda/trials/build.sh NEW_PLUGIN_DIRECTORY` on
the SM120 test host. Use the normal CUDA, cuBLAS and JSON include paths.
The script runs capacity, reset, resume, normalization and attention tests
before building into a new directory. Use only with a disposable runtime
copy. Ordinary builds do not define `MUXRT_TRIAL_PREFILL`.
For an installed trial, use the [decoder archive procedure](../../replays/benchmarks/decoder_panel/README.md#test-installed-decoder-archives). It runs the same tests and packages the checked worker.

The trial uses 16-row blocks for compatible recurrent layers. Each head needs 128 key
and value channels. The layer reuses its projection and output storage
only when both padded vectors and block records fit. History and the
FP32 state remain owned by the session. Incomplete final blocks write
only real positions. The original window also controls input RMS reduction
and recurrence even on a one-row tail. Only new rows consume input IDs. A compatible
trial stores up to 16 filtered rows and their controls per recurrent layer
and slot. The matrix state advances at a tile or window boundary. Reimport
the deployment to reserve the new state groups. Run
`bash extensions/hybrid-cuda/check-fragments.sh HOST DEPLOYMENT PROMPTS [TRACE.json.gz]`
with two slots and a context of 1024. It checks both request orders against
serial execution, including scores, prefill progress and two decode steps.
The optional trace contains the minimal fields for replay with
`gzip -dc TRACE.json.gz | jq -e -f extensions/hybrid-cuda/check-fragments.jq`.
Check that the reported `changed` array is empty. Use
`bash extensions/hybrid-cuda/check-windows.sh HOST DEPLOYMENT PROMPTS`
with the trial deployment and timing panel to check greedy ID and score
stability across splits. Use the [full panel replay](../../replays/evidence/graph-checkpoint/hyperflare-bf16/window-rounding/)
for the 16-row reduction boundary. The trial still fails the full
answer retention check. Do not ship the trial binaries.

The trial compiler passes `--trial-prefill` directly to the plugin build
and checks the resulting worker for the blocked recurrence. Setting
`NVCC_PREPEND_FLAGS` alone does not select a trial. The test version uses
the exported graph's FP32 operation order for rotary factors. To probe
the actual query/key kernel, build and run from the repository root.

```sh
nvcc -arch=sm_120 -O3 -std=c++17 -DMUXRT_TRIAL_PREFILL \
  extensions/hybrid-cuda/check-rotary.cu -o "$work/check-rotary"
"$work/check-rotary" > "$work/rotations.bin"
```

Use a temporary directory for `work`. Omit the macro for the standard
formula. The capture contains only rotations of synthetic unit pairs.
AxonMill can compare it offline against the graph factors. Remove the
capture after comparison.

### Precision in the aligned scan plan

The CUDA worker selects a single policy on load, before capturing any
prefill or decode graph. The aligned scan requires the supported SM and
full-reduction projection backend. When the shape also admits a partial
tile and has one key head per recurrent value head, keep the sigmoid in
the FP32 control record, normalize and gate in FP32, and round rotated
queries and keys once at the BF16 output. Each rotary product rounds to
FP32 independently before addition to avoid asymmetric contraction.
Weights, stored activations, convolution history and KV remain BF16.
The matrix state stays FP32. Grouped expansion and portable scan layouts
keep the original intermediate rounding. Scheduler grants, question
content and model names never select the policy.

Use the installed worker for final measurements. In particular, an
instrumented worker that can change precision boundaries cannot certify
the final arithmetic. Verify both exported graphs, the original checkpoint,
segmented requests, and the independent frozen topology.
