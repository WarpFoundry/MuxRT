# Qwen4 FP4-Local · matched comparison pending

[Partial tile carry](causal-carry/) passed 65 CUDA split schedules and 42 full-model histories. Development rose to 248/384 but missed 21 distinct Flare successes. The trial remains offline.

[Recurrent gain precision](recurrent-gain/) reduced development accuracy from 247 to 241 out of 384. The first residual error decreased while distinct losses increased from 19 to 21. Keep the current worker.

[First linear attention](first-path/) showed different recurrent outputs on all 420 rows with equal observed input prefixes. Convolution matched on all 860 equal input windows.

[Cross-engine residuals](graph-match/) differed after the first linear attention on all seven 128-token prompts. The two Flare captures matched byte for byte. Six first-token winners agreed with MuxRT.

[Matched histories](graph-drift/) tracked 81 residual boundaries across 48 positions. The MLP-only trial diverged at the first expert merge and changed five winners under the same input IDs.

[Residual merge trials](merge-policy/) reduced isolated BF16 differences but scored 238 and 245 versus 247 on development. Both increased distinct losses. Keep the uniform worker unchanged.

[Full-vocabulary replay](job-order/) reversed MuxRT expert jobs without changing any of 274,145,280 FP32 scores. No development winner was tied. The 19 distinct losses remain.

[Isolated scale reads](route-boundaries/guards.md) matched adjacent staging for all four GB206 W4A16 fused functions. The original activation reciprocal mismatch remains open.

[Cache audit](cache-bindings/) matched all 30,720 routed projections to the original checkpoint after forced swaps. Flare input calibration remains unresolved.

[Mapped promotions](mapped-promotion/) met all nine timing medians in one 22 GiB comparison. The 512-token prefill and first-token margins were below 1%. Development lost 15 and 12 correct answers from the two Flare passes, 19 distinct questions in total. The reciprocal check is unresolved.

[Paired service and device measurements](fanout-pairs/) missed the 512-token timing gate with a full Flare host pool. MuxRT prefill took 290.66 vs 277.14 ms and TTFT took 289.23 vs 282.92 ms. The smaller 20 GiB scope favored MuxRT. Accuracy and calibration checks remain open.

[Grouped projections](matrix-fanout/) raised installed 512-token decode from 55.34 to 59.16 tokens/s. Device prefill increased to 281.61 ms. Development predictions were unchanged, including eight misses common to both Flare passes. No new paired comparison.

[Uniform matrix reductions](matrix-history/) matched full-history recomputation across 42 requests and 159 positions. Development accuracy was 247/384 with eight common misses. The opt-in worker measured 279.33 ms device prefill and 55.34 tokens/s decode at 512 tokens. No paired release result is available.

[Matrix installation and replay](compute-mode/) passed scored resumption at five lengths. Strict full-history recomputation failed at six of nine lengths, including two changed winners. [Parallel reference verification](reference-prepare/) reduced mean preparation time from 58.81 to 26.09 seconds in four local runs.

[Dispatch experiments](dispatch-review/) preserved all 360 native timing outputs. None of seven trials improved more than three of five long requests. A separate two-partition reduction lost eight correct answers on development. The experimental worker stays at 249/384.

[Placement replay](route-boundaries/) reproduced changes in BF16 partition sums with a single same-expert swap at 256 rows. Fixed and sorted layouts stayed stable. The [installed matrix worker](mixer-schedule/) measured 279.87 ms device prefill at 512 tokens. Paired timing and per-question acceptance remain open.

[Routed activation rounding](routed-activation/) reached 249/384 on development and 343.96 ms service TTFT at 512 tokens. Six questions answered correctly by both Flare passes remain wrong. The matrix path remains experimental.

[Joint prefill scheduling](joint-tiles/) reduced the experimental 512-token first step from 391.60 to 340.89 ms. All 384 development predictions and winning scores matched the previous matrix path, which still misses the quality gate.

[Long prefill profile](prefill-budget/) measured 205.62 ms of MXFP8 and 195.23 ms of routed work at 512 tokens. Both exact-output variants took longer. Improving only one group would leave the other kernels above the historical reference time.

[Page-locked preloaded experts](pinned-preload/) reduced service TTFT in 30 of 30 pairs. At 512 tokens the median fell from 608.06 to 559.32 ms. The 128-token decode median fell 4.8%. Keep this profile opt-in.

[Host route workspace](route-workspace/) reuses queues across layers. Development first steps fell from 489.63 to 481.37 ms on a 24-question subset. All score digests matched. Decode results were mixed.

[First-layer router replay](router-order/) isolated 975 top-eight membership changes on tied scores. Three development trials scored 233, 238 and 238 out of 384 against 245 for native. Production remains unchanged.

[Matched transfer sets](transfer-sets/) distinguish equal transfer counts from equal source slots. Two 256-token prompts retained byte-identical MuxRT scores across one or two grants.

[Layer transfer tracing](layer-traffic/) found different Flare scores at the minimum device pool. One terminal graph showed different transfer counts by layer 1, before the first full attention layer.

[Shared projection dispatch](fanout-span/) reduced the 512-token native first step from 606.55 to 599.62 ms on changing prompts. All 1,080 vocabulary rows matched the control.

[Long prefill matrix scheduling](matrix-prefill/) reduced the 512-token native first step from 611.33 to 452.96 ms. Development accuracy fell from 245 to 234 correct out of 384. The worker keeps its existing dispatch.

[First-layer W4A16 replay](fused-order/) found unchanged expert outputs and partition sums despite 25,108 job moves at 256 tokens. Full-model repeatability remains open.

[Eight-job expert groups](eight-routes/) increased first-step time at 128 and 512 tokens. The 224-job scheduler keeps groups of four.

[Prefill workspace reuse](prefill-workspace/) cut launches from 6,814 to 3,481 for 512 tokens. All ten paired service requests reached the first token sooner. Short-input results were mixed.

[Deferring restored experts](deferred-restores/) preserved cache access order and output scores but slowed every paired development request. The original dispatch order remains in use.

[Route packing replay](route-order/) found that the 256-row reference packer moved jobs on fixed input. Replaying those orders inside native experts preserved every output score on both tested prefixes.

[Route coefficients in launch arguments](route-coefficients/) removed a blocking prefill copy. Both service pairs reduced TTFT at all three lengths. Pooled 512-token decode fell by 0.54%.

[Full-logit candidate screening](warp-projections/) rejected two schedules that matched every output but increased first-step times at all three lengths.

[W4A16 scale reads](fused-scales/) bound the two direct weight loads to their 512-byte vectors in all four deployed fused kernels. The raw activation reciprocal check still fails.

[Optional expert retention](expert-retention/) reduced host restores on changing prompts. Across two service comparisons the 128- and 512-token medians improved, but 16-token TTFT regressed. Default builds retain shared LRU eviction.

[Expert restore counts](restore-counts/) distinguish host transfers from fresh file loads. Across 24 distinct development prompts the median restored payload was 2,661 MiB despite zero new loads.

A [combined prefill trial](aligned-prefill/) reduced the fixed 512-token first step but lost 13 net development answers and increased median time across distinct questions. Production dispatch is unchanged.

[Terminal queries](terminal-queries/) skip unused final-layer work while preserving all KV writes. The native 512-token probe improved in both run orders with identical full score digests.

[Controlled repeats](request-order/) found identical MuxRT scores on all 246 repeats. Flare changed the winner in two of eight consecutive identical 297-token pairs. Accuracy and speed remain unverified.

The [request-level graph audit](request-graphs/) joined 768 Flare answers to 1,562 observer events. All 37 changed answers occurred with identical graph sequences across two development passes. Of these, 31 had unique winners both times. MuxRT missed 21 distinct reference successes.

The [first mixer replay](mixer-stages/) matched all tested BF16 boundaries for three graph sizes. Different Flare graph sizes changed the merged activation for 127 of 3,072 positions. Extending this dispatch to all residual mixers lost five net development answers. The default worker is unchanged.

The [independent graph prefix replay](first-mix/) found 91 differences in the first grouped normalization across 3,072 positions. Reordering the reduction removed all observed differences at this boundary. Applying the change to every mixer cost five net development answers, so the worker remains unchanged.

The [joint Tensor Core trial](joint-prefill/) lost 22 correct development answers and gained 13. Misses on questions both Flare passes got right rose from 9 to 15. The default worker is unchanged.

The [grouped expert replay](grouped-strides/) reduced warm 512-token TTFT in all 20 pairs. Medians fell from about 671 to 644–645 ms with the host input cache. All 768 MuxRT answers were unchanged. Decode gains did not repeat across series.

The [known-stride replay](known-strides/) reduced 512-token median TTFT from 731.60 to 672.50 ms with swap disabled. Both builds used the same host input cache. All 768 answers and development logits matched the control.

The [phase-specific MXFP8 audit](mx-phases/) compares all recorded Flare continuations under the same token history. Direct BF16 decode gained five and lost three matches on histories with four identical reference winners. The installed worker remains unchanged.

The [host input cache](input-cache/) reduced median 512-token TTFT from 787.81 to 727.86 ms, at the cost of 11,957 MiB in additional host budget. All 768 MuxRT answers and the development vocabulary digest were preserved.

The [combined reader replay](header-load/) preserves all 768 answers and the development vocabulary digest. Across two processes, 512-token TTFT medians were 790 and 791 ms. Decode varied from 44.25 to 67.83 tokens/s.

The [native FP4 build](native-fp4/) retains all 768 MuxRT answers. The new five-round MuxRT service probe measured 836 ms median first-token latency at 512 input tokens. The independent comparison remains open.

The [December 30 GB206 replay](gb206-replay/) covers five alternating client rounds, five separate device rounds and two full Flare answer passes. MuxRT missed all three speed targets at each prompt length and lost 20 answers common to both passes. Activation calibration equivalence is still unverified.

[Raw candidate rankings](raw-rankings/) locate the correct token in both frozen panels and compare the earlier BF16 cache control.

[First-route expert residency](first-route/) compares two AxonMill plans on the same worker.

[Parallel input preparation](parallel-input/) covers reversed run order, scored continuation and cancellation.

The [recurrent span replay](recurrent-span/) saves 13,440 launches for a 512-token prompt.

The [bounded upload trials](upload-ring/) improved first-token latency with inconsistent decode results.

The [MXFP8 Tensor Core experiment](mx-tile/) lost previously correct answers and is excluded from the default worker.

The [full-tile dispatch replay](full-dispatch/) covers grouped BF16 and MXFP8 projection grids.

The [lookup and convolution replay](lookup-tiles/) compares two tiled runs with a fresh control.

The [three-model replay](shared-residency/) covers cancellation, capacity denial and idle eviction on one GPU.

The [development plan](../../../../docs/development-plan.md#当前研发目标2026-12-27)
defines the completion criteria. This directory records the checks performed
on 2026-12-27 and the [local Flare run](flare-local/) on 2026-12-29. The signed core constrains sampling and speculative decoding. Matched results remain unavailable.
See the [batched prefill measurements](batched-prefill/) for the subsequent native execution changes and five-round regression.
The [vectorized worker](vector-projections/) also ran with a [smaller host allocation](compact-residency/) on both frozen panels and five service rounds.
The [device-side ranking replay](device-routing/) compares three subsequent workers with the same allocation.
[Prefill matrix and placement trials](placement-trials/) record two rejected alternatives.
[Parallel causal queries](causal-tiles/) reduced 512-token TTFT to 3,759.78 ms with all 768 previous answers unchanged. The Flare comparison remains unmatched.
[Shared projections and routed groups](projection-groups/) compare four worker builds and three memory grants on the original inputs.
[Intermediate precision trial](precision-boundaries/) records a rejected arithmetic change and the impact of tied scores.

| Check | Evidence | Status |
|---|---|---|
| Original checkpoint | All nine local shard SHA-256 hashes match the [NVIDIA source revision](https://huggingface.co/nvidia/Qwen4-35B-A3B-FP4-Local/tree/fffdb878884da620f04712f9f7c787ef8c5cd546). The local index lists 127,184 tensors and 34,306,570,716 bytes. | Source pinned |
| Flare 0.7.8 | Verified the signed deployment and 23 files for [gb202-tp1-pool](https://huggingface.co/nvidia/Qwen4-35B-A3B-FP4-Local/tree/cd5461b6225dc207b1a819463d19f44febb35c28). | Real text generated, diagnostic only |
| MuxRT | The optional native CUDA plugin imports the pinned source and generates text. The default bundle tested earlier lacks this plugin. | Single-session tests below |
| Accuracy and performance | Use the [frozen question panels](../../../benchmarks/decoder_panel/questions/) and [timing client](../../../benchmarks/decoder_panel/q4-speed/). Both engines must generate under matched settings. | Paired results pending |

## Read-only checks

Run from the repository root. Set CHECKPOINT to the original model directory.
Use the same directory before and after running each engine. The
[manifest](input.sha256) pins 21 local files including the exported model
configuration, scales configuration and tokenizer assets.

```bash
bash replays/evidence/graph-checkpoint/qwen4-fp4-local/verify-input.sh "$CHECKPOINT"
```

To repeat the original default-bundle import probe without the optional plugin, set HOST to the MuxRT executable and DEST to
a fresh directory path outside the checkpoint.

```bash
MUXRT_LOCAL_STORAGE=reference "$HOST" import "$CHECKPOINT" "$DEST" --context-tokens 1024 --max-sessions 1
```

The prepared core's primary file has SHA-256
`8411ba85fdbc4040941baf9eaf386309c09f933784781074e1551b427a6e3755`.
The metadata-only probe was
`flare inspect model.safetensors --unverified --deployment gb202-tp1-pool --json --all`.
It reports the correct repository name, an empty checkpoint revision,
tiered expert offload and a DFlash2 draft configuration. This does not
authenticate the core, establish equality of target weights or tell us
whether speculation is active at runtime. Validate all three before
treating the deployment as a baseline. Keep the separate NVFP4 checkpoint
out of this comparison.

## Original tensor access

[AxonMill a290d4a](https://github.com/WarpFoundry/AxonMill/commit/a290d4a)
produces a read-only layout from the nine original shards. The native
[reader](../../../../extensions/mixed-moe/layout.hpp) checks the shard headers
and index, resolves block, global and input scales by name and exposes row
reads without casting. It is an execution component under development.
The optional generation worker uses direct checkpoint access.

Create the layout with the [offline inspector](https://github.com/WarpFoundry/AxonMill/blob/a290d4a/docs/development.md#inspect-original-mixed-weights), then run the
command from MuxRT. Set LAYOUT to its absolute file path. The native
check requires a C++17 compiler, nlohmann/json.hpp, jq and GNU coreutils.

```bash
bash extensions/mixed-moe/check.sh "$CHECKPOINT" "$LAYOUT"
```

The checked layout covered 127,184 tensor descriptors and 32,047 mixed
matrices, including auxiliary tensors. The test independently extracted
seven rows and their scales from the original files. All 7,944 sampled
bytes matched. Substituting another expert's identically shaped scale in
a temporary layout failed validation. Payload hashes are checked by the
shell harness. The C++ reader checks metadata and ranges at open time.
Text experts require W4A16_NVFP4 and an FP32 scalar input scale even
without an offline layout. Tiny independent shards test rejection of a
missing input scale and an incorrect quantization type.

## Sparse lookup replay

The [worker-side lookup](../../../../extensions/mixed-moe/lookup.hpp) consumes
the original bigram and trigram geometry and fetches selected packed rows
and block scales. It returns proposed history separately so a caller can
discard an interrupted step. Each sequence starts with fresh history.
The model's text EOS ID resets the preceding-token context.
The [reference recipe](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/hyperflare_recipes/recipes/qwen38/ple.py#L759-L789)
describes the table ordering and lookup metadata.

Run the following check with the same inputs and build prerequisites.

```bash
bash extensions/mixed-moe/check-lookup.sh "$CHECKPOINT" "$LAYOUT"
```

The scalar check independently reads three geometry vectors from the
source shard. All 8,192 row indices matched for 512 synthetic IDs,
including adjacent EOS boundaries. The replay reached all 128 table
parts and returned 524,288 packed bytes and 65,536 scale bytes. The
original global scale was 0.0008544921875. Chunk widths 1, 16, 127,
128 and 256 matched one-shot indices, payload bytes and final history.
This covers addressing and transport only. Projection, model outputs
and GPU timings remain unverified.

## Bounded CUDA expert execution

Run the [native expert check](../../../../extensions/mixed-moe/check-experts.sh)
after verifying the source and producing the layout above. Set CUDA_HOME
to the CUDA toolkit root and add the directory containing nlohmann/json.hpp
to CPATH. The default build targets SM120.

```bash
bash extensions/mixed-moe/check-experts.sh "$CHECKPOINT" "$LAYOUT"
```

The [recorded replay](experts.json) used the original BF16 embedding
rows as test inputs for layers 0, 19, 39 and 0 again on one RTX 5060 Ti.
These inputs isolate the feed-forward block. They do not reproduce the
hidden states of a complete decoder. The CPU check independently decodes
packed bytes and accumulates dot products in double precision. Both paths
use normalized top-eight routing with a lower-index tie break, BF16
activations for W4A16 routed experts, group-32 MXFP8 activations for the
shared expert, and a sigmoid shared gate. The arithmetic check follows the
[reference formats](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/hyperflare_recipes/reference/qwen38_quant.py#L209-L241).
Actual Flare activation settings still require verification.

All selected experts and rounded routing probabilities matched. The largest
relative L2 error was 2.06e-5 when rounded up, below the 1e-3 replay limit.
An eight-slot cache held 13.5 MiB of routed weights and block scales. The
warm pass and a reload after replacing the entire cache reproduced the
same GPU results. Cache sizes exclude shared weights, scratch and staging.

The prefill check uses eight rows from three distinct embedding IDs. Two
separate cold two-slot caches handle the same inputs. Grouping by expert
reduced loads from 64 to 22. The worker then reduced contributions
in each row's original routing order. The replay checks exact equality
against separate decode calls and rejects an undersized workspace. Load
counts measure transfers for this pattern. They are not latency or
throughput results. The implementation still uses host routing decisions
and serial matrix-vector launches within a group.

## Standalone CUDA generation

Run directly from the repository root with CUDA_HOME set to
the toolkit and the C++ JSON header on the include path.

```sh
bash extensions/mixed-moe/check-stream.sh "$CHECKPOINT"
# Optional cross-check against the offline layout
bash extensions/mixed-moe/check-stream.sh "$CHECKPOINT" "$LAYOUT"
```

Both paths returned identical results. The [seven requests](stream.json) exercise a single decoder on the RTX
5060 Ti. It reads the original model, runs all 40 text layers and chooses
the highest scoring token. The raw prompt “The capital of France is”
yielded IDs 11751, 13, 561, 6511. Chunk limits of 1, 3 and 32 gave
identical IDs and winning scores. Germany and Japan yielded first IDs
19241 and 25358. An out-of-range ID was rejected between valid requests.

At each of 12 generation positions the probe reset a second session,
replayed the full prefix and checked exact equality of all 248,320 finite
logits with incremental execution. Both sessions share immutable weights
and a 2,048-slot expert cache. They have separate recurrent, convolution,
lookup and KV state. Only winning scores are saved. This checks internal
consistency. A shared implementation error can pass both paths.

The probe accepts token IDs, uses a fixed generation count and limits
the evaluated prefix to 2,048 positions for full causal attention.
Longer contexts, Flare agreement, task accuracy and
comparative performance remain unverified.

## Optional chat plugin

The original plugin bundle did not recognize this model. The separate
experimental plugin uses the standard MuxRT generation worker. From the
repository root, set CUDA_HOME to a CUDA toolkit supporting sm_120 and
make nlohmann/json.hpp available to the compiler. Set CHECKPOINT to the
original directory. These commands build a local host and plugin.

```sh
export CARGO_TARGET_DIR=$(mktemp -d)
export MUXRT_MODEL_PLUGINS="$CARGO_TARGET_DIR/plugins"
export MUXRT_LOCAL_STORAGE=reference
cargo build --release --locked -p muxrt --features decoder-chat --bin muxrt
bash extensions/mixed-moe/build.sh "$MUXRT_MODEL_PLUGINS"
HOST="$CARGO_TARGET_DIR/release/muxrt"
"$HOST" chat "$CHECKPOINT" 'What is the capital of France? Answer with just the city name.' 16
bash extensions/mixed-moe/check-chat.sh "$HOST" "$MUXRT_MODEL_PLUGINS" "$CHECKPOINT"
```

On the RTX 5060 Ti, three consecutive prompts returned `Paris`, `柏林` and `Paris`.
The plugin selects the original tokenizer-compat directory and formats one
user turn with reasoning off. It uses one session, a maximum evaluated
prefix of 2,048 tokens, a 32-token prefill chunk and 2,048 expert slots.
The fixed CUDA pool owns all model and session allocations. A new request
clears the previous sequence state while retaining the expert weights.
The host stages file references to avoid duplicating the original shards.

The [quality panels](../../../benchmarks/decoder_panel/questions/#qwen4-fp4-local)
are frozen separately. The short chat checks do not measure task accuracy.
The plugin is opt-in and has no release performance claim.

## Optional offline execution plan

[AxonMill bef4ba6](https://github.com/WarpFoundry/AxonMill/blob/bef4ba6/docs/development.md#plan-one-mixed-text-worker)
generated this [candidate plan](plan.json) with SHA-256
`9b03e5c4c5c10451cb86386b98d98fd947f9ae750e4e9dd280682f747cb6e144`.
From the host build above, use a separate plugin directory.

```sh
export MUXRT_MODEL_PLUGINS="$CARGO_TARGET_DIR/planned"
PLAN=replays/evidence/graph-checkpoint/qwen4-fp4-local/plan.json
bash extensions/mixed-moe/build.sh "$MUXRT_MODEL_PLUGINS" "$PLAN"
bash extensions/mixed-moe/check-plan.sh "$MUXRT_MODEL_PLUGINS" "$CHECKPOINT"
bash extensions/mixed-moe/check-chat.sh "$HOST" "$MUXRT_MODEL_PLUGINS" "$CHECKPOINT"
```

The host hashes all 13 declared source files before importing the package.
This adds a full checkpoint read to cold startup. The plugin checks the
operation sequence against its supported graph and configures the generation
chunk and expert cache from the plan. Inspection rejected changes to the
operation, precision, routing, slot count, budget and chunk constraints.

The 24-token, 5,186-slot worker requested 12,144 MiB resident, 16 MiB work
and 128 MiB session memory. The largest observed process reading was
11,714 MiB from one-second nvidia-smi samples. Sampling may miss peaks.
The same three prompts yielded `Paris`, `柏林`, `Paris` in order.
This verifies plan consumption for this topology. No speedup is inferred.

## Raw token regression

The worker uses an index for LRU hits and stages an expert's existing
packed projection and scale bytes together before one upload for slots
up to 8 MiB. The original eight-row expert test still produced the same
[results](experts.json), including forced evictions and grouped execution.
The first three synthetic prompts from the [timing fixture](../hyperflare-baseline/samples.json)
produced the same [48 output IDs](lengths.json) with the previous and
updated workers on the 24-token plan. These are correctness tests.
Concurrent file transfers and cache warmup preclude a performance comparison.

```sh
"$HOST" import "$CHECKPOINT" "$DEST" --max-sessions 1 --context-tokens 2048
bash extensions/mixed-moe/check-lengths.sh "$HOST" "$DEST"
```

## Prepared table comparison

With the verified input and audited LAYOUT above, set CORE to the
gb202-tp1-pool core directory containing model.safetensors and weights.

```sh
bash replays/evidence/graph-checkpoint/qwen4-fp4-local/verify-table.sh "$CHECKPOINT" "$LAYOUT" "$CORE"
```

All 128 packed weight shards (10,240,229,376 bytes) and 128 block scale
shards (1,280,028,672 bytes) matched in numeric shard order. The local
Flare weight file was populated from the downloaded header and the
original packed rows. Its full SHA-256 is
`190a45ac7b73e33898b14a8b27b010620fed6b97fcd535fb3ad817757377dc8e`,
matching the published deployment object. The scale file was downloaded.
The tokenizer matched byte for byte. The templates matched after removing
the cache and generation annotations. Use identical raw token IDs for
the comparison. This byte comparison does not verify the global scale, remaining
tensors, signature or execution settings.

## Signed Flare deployment

The [Flare 0.7.8 inspection](deployment.json) verified the NVIDIA signature
for gb202-tp1-pool. The 23 files total 34,040,773,277 bytes. The
[deployment digests](flare.sha256) use Hugging Face revision
`cd5461b6225dc207b1a819463d19f44febb35c28`. The publisher profile
matches the one at the pinned source revision. Recheck with:

```sh
bash replays/evidence/graph-checkpoint/qwen4-fp4-local/verify-deployment.sh "$FLARE" "$CHECKPOINT" "$CORE"
```

Inspection does not trust a key for execution or launch a server.
The preparation record names the repository but leaves the checkpoint
revision empty. DFlash2 appears in the export command. Effective
runtime settings still need a live check.

After signature verification, compare the inline lookup metadata using
the v2 field definitions from [Flare core.proto](https://github.com/NVIDIA/hyperflare-inference/blob/22853e7540442a10958619f8ce3394e18d464ea2/helios/proto/core.proto).
This offline check is scoped to the pinned container and its single table.

```sh
evidence=replays/evidence/graph-checkpoint/qwen4-fp4-local
g++ -O1 -std=c++17 -Isrc/platform/native/include "$evidence/verify-lookup.cpp" -o "$CARGO_TARGET_DIR/verify-lookup"
"$CARGO_TARGET_DIR/verify-lookup" "$CHECKPOINT" "$CORE"
```

The global scale matched as four original FP32 bytes. The deployment
uses the same vocabulary without remapping and the same EOS handling,
16 head orders, multipliers, moduli and offsets. This completes the
lookup comparison. Runtime agreement for the full model
is still open.

## Text checkpoint coverage

Run the offline checks against the pinned sources. The command reads the
entire checkpoint and deployment multiple times. Keep it separate from
timing runs. It uses the audited AxonMill layout specified above, the
Flare inspection CLI, libzstd.so.1 and a C++17 compiler with nlohmann/json.hpp.
It requires no CUDA execution and writes no model files.

```sh
bash replays/evidence/graph-checkpoint/qwen4-fp4-local/verify-weights.sh \
    "$FLARE" "$CHECKPOINT" "$LAYOUT" "$CORE"
```

| Original tensor group | Count | Original bytes | Comparison |
|---|---:|---:|---|
| Routed expert weights | 30,720 | 16,106,127,360 | Every NVFP4 code across 10,240 expert records |
| Routed expert block scales | 30,720 | 2,013,265,920 | Every E4M3 element after compressed storage expansion |
| Expert input and global scales | 61,440 | 245,760 | Exact FP32 results under the deployed scale convention |
| Lookup shards and block scales | 256 | 11,520,258,048 | Original bytes in numeric shard order |
| Resident weights and parameters | 1,212 | 3,781,724,416 | Disjoint raw initializer ranges |
| Lookup metadata | 4 | 284 | Three integer vectors and one FP32 global scale |
| **Autoregressive text target** | **124,352** | **33,421,621,788** | **Excludes vision and draft tensors** |

The [routed check](verify-routed.cpp) reads the external extent directory
and traverses 64-output by 16-input tiles. A bijection check covers all 512
byte positions in one tile. The [scale check](verify-scales.cpp) reconstructs
each packed plane from its row bases, four-bit codes and indexed exceptions.
It compares each byte to the original scale code plus the deployed bias of
120. The FP32 global multiplier has a compensating power-of-two adjustment.
Input scales are compared in the reciprocal representation used at
deployment. The 160 vectors cover both halves of every fused gate/up pair
and all down projections.

The [resident check](verify-resident.cpp) records the first two full matches
per tensor in the verified memory map. The [match list](resident.json.gz)
contains 951 raw-only matches, 261 with both raw and tiled scale copies,
and four empty entries handled by the separate lookup metadata check.
The 2,832 auxiliary tensors (884,948,928 bytes) belong to vision or MTP
and are outside this non-speculative text comparison.

This establishes content coverage for this deployment. The prepared
checkpoint revision is empty. Matching bytes alone cannot establish which
operands the graphs consume, activation arithmetic or equivalent outputs.
Keep the paired performance and quality gates open until measured.

## Sparse input and session checks

The positional reader returned the same 589,824 bytes as the original
buffered reader on the 8,192-row lookup test across 128 partitions. The
[lookup test](../../../../extensions/mixed-moe/check-lookup.sh) checks
the digest of the packed rows followed by their block scales as well as
the independently computed indices. This tests data access only.

Run the session check against a fresh installed deployment. It generates a
fixed sequence, interrupts a different prompt after its first streamed token,
requires both the cancellation acknowledgement and terminal cancellation,
then checks the original sequence again in the same service. Keep the JSONL
transcript with the run. The test command alone does not establish a pass.

```sh
bash extensions/mixed-moe/check-cancel.sh "$HOST" "$DEST" > cancel.jsonl
```

## Optional host backing for routed experts

[AxonMill b7258ed](https://github.com/WarpFoundry/AxonMill/commit/b7258ed)
adds a host grant to the existing execution plan. With 12,288 MiB on the
GPU and a host ceiling of 11,264 MiB the installed worker requests 11,231
MiB of host memory. The plan keeps the same input hashes and operation
order. Each layer reserves its first 101 experts on the GPU on first use.
A shared LRU handles the remaining 6,200 experts with 1,146 GPU slots.
On first access the worker retains the packed projection bytes and original
scale descriptors in host memory. It copies those bytes on subsequent
misses. The default plan still uses the file-backed LRU without host copies.
Neither policy retains prompt state between requests.

The [CUDA replay](tier-replay.json) exercised eight rows of the same layer
using three device slots. The test assigns a fixed quota covering exactly
one selected expert to force both paths. On the second pass one fixed
expert hit and 21 host restores required no new expert file loads.
Both passes produced the same 16,384 FP32 outputs as the original
file-backed calculation. This component test does not measure end-to-end
speed, system memory pressure or accuracy on the question panels.

```sh
bash extensions/mixed-moe/check-experts.sh "$CHECKPOINT" "$LAYOUT"
bash extensions/mixed-moe/build.sh "$PLUGINS" "$TIER_PLAN"
bash extensions/mixed-moe/check-plan.sh "$PLUGINS" "$CHECKPOINT"
```

Use the [offline planner](https://github.com/WarpFoundry/AxonMill/blob/main/docs/development.md)
with `--device-mib 12288 --chunk 24 --host-mib 11264` for TIER_PLAN.

## Development panel · MuxRT only

On 2026-12-27 the installed host with the file-backed 5,186-slot plan
answered **239 of 384** questions correctly (62.24%). Two outputs were
outside the choices and count as wrong. This frozen subset has 64 questions
each in business, economics, history, math, philosophy and psychology.
It is not the full MMLU-Pro benchmark. The [summary](development-muxrt.json)
includes subject counts and the SHA-256 of both input and output files.
Raw question IDs and token sequences stay local.

The worker used the indexed expert cache recorded in [39dd2e6f](https://github.com/WarpFoundry/MuxRT/commit/39dd2e6f)
with [the original plan](plan.json), before positional reads and optional
host backing. The executable SHA-256 values were
`9f2801be58a40d020dd58d5d711d25ca35f895b2b17ec71cc700164689f6a9b5`
for the host and
`a190bde6c2ddbe3a4a9fe2a4239a60b0fbfb3e7931191e6d7d051abe99a16ca8`
for the worker. No timing claim is made for this quality run. Repeat both
splits on one final build and compare with the independent Flare answers
using the frozen paired scorer before making a parity claim.

```sh
tool=replays/benchmarks/decoder_panel/questions
bash "$tool/run-q4.sh" "$HOST" "$DEST" q4-inputs/questions.json > muxrt-dev.jsonl
bash "$tool/summarize-q4.sh" q4-inputs/questions.json muxrt-dev.jsonl
```

## Installed service regression on 2026-12-27

The [file-backed plan](plan.json) and [host-backed plan](tier-plan.json)
both reproduced all 48 saved IDs at 16, 128 and 512 prompt tokens. Each
service also acknowledged a live cancellation, emitted a terminal
`cancelled` error and reproduced the original 16 IDs on the next request.
The [record](session-regression.json) contains both worker hashes, the ID
arrays, cancellation frames without local device identifiers, and resource
counters from the separate three-length runs. Repeat with
`check-lengths.sh` and `check-cancel.sh` under `extensions/mixed-moe`.

| Three-length worker | Sampled VRAM peak (MiB) | RSS high water (MiB) | Storage reads observed (MiB) |
|---|---:|---:|---:|
| File backed | 11,714 | 285 | 9,966 |
| Host backed | 11,714 | 6,439 | 9,799 |

The [observer](../../../benchmarks/decoder_panel/q4-speed/) sampled the
GPU worker every 250 ms. The table excludes the parent host, import and
other processes. Some process tree totals were unavailable, so the table
uses only per-worker counters. Neither worker reported swapped pages.
The two short runs had different page cache histories and included initial
loads. The small difference in bytes read does not establish a steady-state
advantage. No Flare numbers enter this regression.

## One MuxRT timing arm · diagnostic only

The [timing client](../../../benchmarks/decoder_panel/q4-speed/) ran
`q4-speed muxrt 0 "$HOST" "$DEST"` with the installed host-backed plan.
The [nine requests](tier-speed.jsonl.gz) include six warmups and one
measured sample per length. The [resource log](tier-speed-resources.jsonl.gz)
uses the same monotonic clock. The GPU UUID is replaced by GPU-0 in both
files. Three incomplete tree samples have null totals. The worker reached
11,714 MiB sampled VRAM and 7,652 MiB RSS high water. Input IDs are random
and unrelated to the question panels.

| Input tokens | CUDA prefill sum (ms) | Client TTFT (ms) | Next 15 tokens (ms) | Decode tokens/s |
|---:|---:|---:|---:|---:|
| 16 | 738.69 | 739.46 | 818.03 | 18.34 |
| 128 | 4,678.95 | 4,680.84 | 646.22 | 23.21 |
| 512 | 17,451.99 | 17,457.77 | 680.59 | 22.04 |

CUDA prefill sums the worker's per-chunk stream intervals. TTFT measures
from sending the request to reading the first ID. Decode uses 15 divided by
the elapsed seconds between the first and last IDs. These observations
cannot establish a median or a comparison with Flare. Repeat the complete
alternating protocol from scratch for qualification.

## Main K/V storage alignment

The [signed buffer inventory](deployment.json) contains 20 main cache
buffers across the ten full-attention layers. Each K and V page is
64 × 2 × 256 E4M3FN elements. The separate ten compressed selector buffers
use BF16. The worker covers up to 2,048 tokens and includes every causal
position within this selection budget. It does not implement longer-context
selector pruning. Its recurrent matrices remain FP32.

The earlier runs above used BF16 main K/V and cannot qualify as matched
precision. The new [candidate plan](tier-kv-plan.json) selects E4M3FN K/V
with unit scale. All non-state fields match the [BF16 plan](tier-plan.json).
The source index has no K or V scale tensors. In the local Hyperflare recipes
checkout at `00a856af7f1e320bfe35762a10afe9957304b3cc`, the qwen4_35b recipe
in `recipes/qwen38` loads paired scales in `weights.py` and defaults absent
scales to one in `attention.py`. The signed buffer inventory proves storage
type only. It cannot verify a running graph's scale values or activation
arithmetic.

[AxonMill 822b8e4](https://github.com/WarpFoundry/AxonMill/commit/822b8e4)
exports this policy with `--kv-dtype float8_e4m3fn`. The opt-in worker
converts BF16 keys after rotation and BF16 values into transient FP8 storage.
Weights and their scales are unchanged. The installed manifest was checked.
The CUDA component test verified finite BF16 input rounding against scalar
E4M3, rotated key writes, and attention reads at lengths 1, 63, 64 and 65
against the exact code points expanded to BF16.

```sh
bash extensions/mixed-moe/check-kv.sh
bash extensions/mixed-moe/build.sh "$PLUGINS" replays/evidence/graph-checkpoint/qwen4-fp4-local/tier-kv-plan.json
bash extensions/mixed-moe/check-plan.sh "$PLUGINS" "$CHECKPOINT"
bash extensions/mixed-moe/check-stream.sh --kv-e4m3 "$CHECKPOINT" "$LAYOUT"
```

## Development split replay with host backing

The [host-backed worker](https://github.com/WarpFoundry/MuxRT/commit/a03814b5)
reproduced the [development result](development-muxrt.json) exactly. The
two 384-line response files were byte-identical, including every prompt
ID and answer token. Both scored 239/384 with two out-of-choice answers.
Both used **BF16 main K/V**, so neither qualifies for the E4M3 comparison.

| Worker | Peak RSS | Sampled VRAM peak | Last observed storage read counter | Largest sampled swap |
|---|---:|---:|---:|---:|
| Original file-backed worker | 285 MiB | 11,714 MiB | 1,287,148,302,336 B | 0 MiB |
| Host-backed worker | 10.13 GiB | 11,714 MiB | 21,357,232,128 B | 124.4 MiB |

The [worker samples](development-workers.jsonl.gz) retain one process
identity per run. Linux `read_bytes` and `VmHWM` are cumulative over that
worker's lifetime. The file-backed observer started late, so its sampled
VRAM and swap maxima cover only the recorded portion. These readings
exclude the parent and any storage I/O after the last sample. The host
worker also used positional reads. OS page cache histories and competing
I/O differed. The observed 98.34% reduction in storage reads cannot be
attributed solely to placement or interpreted as a throughput gain.

```sh
gzip -dc development-workers.jsonl.gz | jq -s 'group_by(.mode)[] |
  {mode:.[0].mode, samples:length, rss:map(.peak_rss)|max,
   vram:map(.vram)|max, storage_reads:map(.read_bytes)|max, swap:map(.swap)|max}'
```

## Routed activation precision

After deployment verification, `verify-weights.sh` compares the kernel
nodes of all 43 graphs against [the pinned counts](graph-precision.json).
The probe reads the inline rank and the compressed graph records using
the field numbers in Hyperflare 22853e75's `helios/proto/core.proto` and
`runtime_core.proto`. It resolves node function IDs against the rank table
and checks membership in each graph's declared functions.

| Graphs | Count | A4PackedQuantize per graph | A4PackedPrefillGemm | W4A16FusedMoeKernel |
|---|---:|---:|---:|---:|
| prefill512 through prefill4096 | 5 | 78 | 156 | 0 |
| prefill128, prefill256 and terminal_prefill variants | 7 | 78 | 156 | 1 |
| speculative variants including speculative1x1 | 14 | 0 | 0 | 40 |
| Other graphs | 17 | 0 | 0 | 0 |

The same probe groups the serialized records at each top-k router. The
letters in `routing.record_order` denote router (R), A4 quantization (Q),
A4 GEMM (G), fused A16 MoE (F) and top-k sum (S). Other nodes are omitted.
Repeated sequences are run-length encoded. In the five large non-terminal
prefill graphs there are 39 `RQGGSQGGS` segments. The seven other prefill
graphs append one `RFS` segment. All 14 speculative variants contain
40 `RFS` segments. Every matching sum symbol has the same four visible
pointer types in order, BF16, BF16, FP32 and I32. The probe also counts
specific PLE, residual combine and shared SwiGLU symbols. A missing name
can reflect a different implementation of the same operation.

These counts describe encoded calls. They cannot establish the graph selected
for a request, actual scheduling order, buffer contents, layer mapping
or whether speculation was enabled. MuxRT's
all-W4A16 expert run is a control. A matched comparison requires tracing
the prefill and decode paths and checking activation scaling separately
from the stored FP4 weights.

### Opt-in prefill policy

[AxonMill d3346d4](https://github.com/WarpFoundry/AxonMill/commit/d3346d4)
emitted [this plan](tier-a4-plan.json) from the pinned checkpoint. It differs
from the E4M3 KV plan only in `routing.prefill_activation`. To reproduce
from the repository root with an isolated plugin directory, run

```sh
bash extensions/mixed-moe/build.sh "$PLUGINS" replays/evidence/graph-checkpoint/qwen4-fp4-local/tier-a4-plan.json
bash extensions/mixed-moe/check-plan.sh "$PLUGINS" "$CHECKPOINT"
bash extensions/mixed-moe/check-experts.sh "$CHECKPOINT" "$LAYOUT"
```

The runtime uses the prefill grant even for a one-token tail. For routed
projections in layers 0–38 it rounds BF16 activations in groups of 16 to
E2M1 with an E4M3 block scale and the checkpoint's reciprocal input scale.
It evaluates the rounded values in FP32 scratch. No packed tensor-core
speedup is assumed. Layer 39, shared experts and decode keep their original
paths. The [algorithm reference](https://github.com/local-inference-lab/flashinfer/blob/52fc207a4342840f2422349f9f7cbba14054195e/flashinfer/experimental/b12x/moe/_shared/kernels/w4a16/prefill_a4.py)
is external to the build.

The [expert replay](a4-experts.json) passed midpoint, zero-scale and saturation
checks. Eight rows produced identical A4 results when grouped with host
restores and when submitted individually with a small device cache. The
cumulative counters include both A16 and A4 replays. The scalar error values
in the file refer only to A16. This is a local consistency test. End-to-end
A4 accuracy, graph selection and paired performance remain open.

## Frozen BF16 KV control on both splits

The host-backed [plan](tier-plan.json) used W4A16 routed experts and BF16
main K/V. The same installed worker completed both frozen panels with
one greedy answer token per question. Out-of-choice responses count as
incorrect. These results are controls for precision changes within MuxRT.

| Split | Correct | Accuracy | Outside choices |
|---|---:|---:|---:|
| [Development](development-muxrt.json) | 239/384 | 62.24% | 2 |
| [Holdout](holdout-bf16-kv.json) | 251/384 | 65.36% | 6 |

The worker SHA-256 was
`f8c0849e3f7b9d77c9849e867d10bf9833a97caeeafd6f4dc3b0e1571bf9ca4f`.
The [holdout worker log](holdout-bf16-worker.jsonl.gz) contains 16,202
samples from a single process. Its sampled VRAM peak was 11,714 MiB.
Repeat the development commands with `q4-inputs/holdout.json` and a new
response file. Do not combine these scores with runs using another plan.

## A4 prefill and E4M3 KV on MuxRT

The [direct replay](a4-stream.json) passed all 12 full-vocabulary score
comparisons, including repeated prompts after a rejected ID and a one-token
prefill tail. The recomputation keeps the prompt in A4 and replays generated
history in A16. Two short prompts produced different continuations from
the [earlier control](stream.json). The change includes both activation and
cache precision. Neither change can be isolated from this comparison.

```sh
bash extensions/mixed-moe/check-stream.sh --kv-e4m3 --moe-a4 "$CHECKPOINT" "$LAYOUT"
```

A separate installed service using [tier-a4-plan.json](tier-a4-plan.json)
ran round 0 of the [scored client](../../../benchmarks/decoder_panel/q4-speed/).
The worker SHA-256 was
`84d517130381f7626e4b584aed87e1b33c63313c152402f51aa507107eca62c7`.
The [nine requests](a4-speed.jsonl.gz) include six warmups. The
[resource samples](a4-speed-resources.jsonl.gz) show one GPU worker with
11,714 MiB peak sampled VRAM. Both files replace the local GPU UUID with GPU-0.

| Prompt tokens | Prefill chunks | Sum of stream intervals (ms) | Client first token (ms) | Following 15 intervals (ms) | Decode tokens/s |
|---:|---:|---:|---:|---:|---:|
| 16 | 1 | 753.39 | 753.85 | 857.82 | 17.49 |
| 128 | 6 | 4,675.79 | 4,677.06 | 604.07 | 24.83 |
| 512 | 22 | 21,693.61 | 21,703.75 | 772.48 | 19.42 |

Each row contains a single measured request. These stream intervals include
idle time between submissions. They do not measure kernel busy time or
establish performance against Flare.

## Prefill workspace experiment

The [512-row plan](wide-a4-plan.json) was generated by
[AxonMill f7bdf8b](https://github.com/WarpFoundry/AxonMill/commit/f7bdf8b).
Only the prefill chunk and the resulting expert slot count differ from
the 24-row A4 plan. The 512-row worker reserves 44 additional MiB and
fits 5,160 GPU slots under the same 12,288 MiB grant. The default remains
32. This trades fewer expert reloads for longer scheduling intervals.
The installed length and cancellation checks use the [first three warmup
outputs](a4-lengths.json) from the archived 24-row scored arm when testing
this activation and cache combination. The checks verify the stored
reference against that arm before making requests. The BF16 reference
remains separate. An accepted allocation alone establishes no speed gain.

## Frozen A4 prefill and E4M3 KV results

The same installed 24-row worker as the scored timing arm completed both
panels. Each prompt produced one greedy token. The 512-row experiment did
not supply any of these answers. The [comparison script](../../../benchmarks/decoder_panel/questions/compare-q4-plans.sh)
compares each response with the corresponding BF16 KV control above.

| Split | A4 correct | Outside choices | Same token | Newly correct | Previously correct, now wrong | Changed, both wrong |
|---|---:|---:|---:|---:|---:|---:|
| [Development](development-a4.json) | 246/384 (64.06%) | 4 | 327 | 22 | 15 | 20 |
| [Holdout](holdout-a4.json) | 247/384 (64.32%) | 5 | 316 | 18 | 22 | 28 |

[Development transitions](development-transitions.json) and
[holdout transitions](holdout-transitions.json) include hashes of both raw
response streams and the frozen panel. The development gain of seven
answers did not carry over to holdout, where the candidate lost four net.
Both main KV storage and routed prefill arithmetic changed. These results
cannot attribute the difference to either choice alone. No Flare answers
were used, so the cross-engine accuracy requirement remains open.

### 24 versus 512 rows on the installed A4 worker

The [512-row request log](wide-speed.jsonl.gz) matched every token and
selected log probability in [the 24-row run](a4-speed.jsonl.gz), including
warmups (144 tokens). Its worker SHA-256 was
`9c1f8b00ce68bd7da6899c1e0bba5cf1a84a20179d0f3305841c9a2455854b7c`.
[Cancellation](wide-cancel.jsonl.gz) produced an acknowledgement and
terminal cancellation, then the original output on a fresh request.
[Memory samples](wide-speed-resources.jsonl.gz) peaked at 11,714 MiB VRAM.

| Input | 24-row TTFT (ms) | 512-row TTFT (ms) | 24-row decode (tok/s) | 512-row decode (tok/s) |
|---:|---:|---:|---:|---:|
| 16 | 753.85 | 806.65 | 17.49 | 17.39 |
| 128 | 4,677.06 | 4,672.89 | 24.83 | 24.07 |
| 512 | 21,703.75 | 18,779.88 | 19.42 | 18.20 |

These are separate single observations under different page cache histories.
In particular, the 512-row version was slower in all three decode windows.
A separate CUPTI run measured the following for the 512-token prompt.

| Chunk | Kernel launches | Sum of kernel times (s) | H2D bytes | H2D time sum (s) | Activity union (s) | Span (s) |
|---|---:|---:|---:|---:|---:|---:|
| [24](a4-device.json) | 2,056,346 | 14.16 | 4,322,951,168 | 0.60 | 14.80 | 21.88 |
| [512](wide-device.json) | 2,056,199 | 13.61 | 5,053,743,104 | 1.18 | 14.84 | 44.24 |

The larger chunk did not reduce observed transfer volume. The two runs
had very different idle intervals. The traces alone do not determine why.
Both [24-row](a4-instrumented.jsonl.gz) and [512-row](wide-instrumented.jsonl.gz)
instrumented requests matched their respective uninstrumented output IDs
and scores. GPU UUIDs are replaced by GPU-0. Uncompressed worker TSV hashes
for the retained local traces, in the same order, are
`59fcc303539a74268394626b9bd87f0514739ac6f7167e76b0ec3c0ee66b4bf0`
and `b857bf0eba2e72dd8feaf6bb183f38734ed070ca08ceff19e227a8e8430a0ff8`.

### Grouped routed projection experiment

An experimental worker batched up to eight tokens assigned to an expert
and scattered contributions back to their original reduction slots. The
[patch](grouped-rows.patch.gz) applies to MuxRT 8835c3eb. Its worker hash
was `1e6d98889efaa8fb6c318735c2041cd41e55e69ebad31df83277b032f68a288f`.
The expert replay passed. Both chunk sizes matched the corresponding
unmodified run on all nine request sequences and every selected log
probability. Each row below shows one measured request after two warmups.

| Chunk | Prompt tokens | Original TTFT (ms) | Grouped TTFT (ms) | Original decode (tok/s) | Grouped decode (tok/s) |
|---:|---:|---:|---:|---:|---:|
| 24 | 16 | 753.85 | 874.08 | 17.49 | 14.45 |
| 24 | 128 | 4,677.06 | 5,159.81 | 24.83 | 21.32 |
| 24 | 512 | 21,703.75 | 19,792.68 | 19.42 | 19.15 |
| 512 | 16 | 806.65 | 1,378.30 | 17.39 | 9.39 |
| 512 | 128 | 4,672.89 | 6,784.03 | 24.07 | 17.99 |
| 512 | 512 | 18,779.88 | 23,910.48 | 18.20 | 16.11 |

[24-row requests](group-a4.jsonl.gz) and [resource samples](group-a4-resources.jsonl.gz)
were collected after [512-row requests](group-wide.jsonl.gz) and
[resource samples](group-wide-resources.jsonl.gz). System I/O pressure
varied, and the workers were tested at different times. These observations
do not isolate a causal effect. Only one TTFT window improved and none of
the decode observations improved. The experiment stays out of the runtime.

## Cross-architecture session regression

Run `bash replays/benchmarks/decoder_panel/check-resume.sh "$HOST" "$DEPLOYMENT" --scores`
for an installed model. Use `bash scored-resume/check.sh` here to verify
the saved results. The same host (SHA-256
`9f2801be58a40d020dd58d5d711d25ca35f895b2b17ec71cc700164689f6a9b5`)
ran all three workers. Each request generated 16 greedy tokens, first in
one pass and then in segments of 1, 7 and 8. Inputs were 16, 128, 512,
513 and 1,009 tokens long.

| Model | Import settings | Split vs continuous | Previous build |
|---|---|---|---|
| SmolLM2-135M-Instruct | Plain dense CUDA, 1,024 context, two sessions | 80 IDs and scores equal | 80 unscored IDs equal |
| Qwen3-0.6B | QK norm dense CUDA, 1,024 context, two sessions | 80 IDs and scores equal | 80 unscored IDs equal |
| Qwen4-35B-A3B-FP4-Local | A4, E4M3 KV, chunk 24, 2,048 context, one session | 80 IDs and scores equal | 80 IDs and scores equal |

The dense workers were built from a clean source snapshot without optional
cuBLAS. Their earlier builds rejected score requests. The mixed worker
already returned scores. The rebuilt workers use a shared greedy score
helper. The session checks cover position and output continuity. They do
not establish multi-model performance or repeat the full quality panels
on the rebuilt binaries.

## Running the independent reference

Run the [full weight check](verify-weights.sh) before timing. The
[repeat check](weights-recheck.txt) matched the first log byte for byte
before replacing the local layout path. The comparison requires a separate
server process. From the repository root, the pinned launcher is

```sh
bash replays/evidence/graph-checkpoint/qwen4-fp4-local/serve-reference.sh --diagnostic \
    "$FLARE" "$CHECKPOINT" "$CORE" 18789
```

The launcher checks the Flare 0.7.8 binary hash, the local publisher file
and the signed deployment contract. It isolates user defaults with an
empty config, binds to loopback and selects one concurrent request, one
draft, a 4,096-token KV limit, disk embedding lookup without row retention,
and zero memory and disk prefix budgets. Capture the actual startup report
including the selected memory pools and graph usage before comparing runs.

The [offline preflight](reference-preflight.txt) verified three signatures
and stopped at first use. The CLI requires the operator to review the
license and signing key. The launcher never supplies a response and
removes its temporary trust store on normal exit. The offline CLI did
not consult the publisher URL. Separately, on 2026-12-27, the
[public publisher profile](https://huggingface.co/nvidia/Qwen4-35B-A3B-FP4-Local/resolve/main/publisher.json)
matched the pinned local file byte for byte. This check grants no execution
permission. No inference measurements are derived from the preflight.
