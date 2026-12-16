# BF16 routed service comparison

Checkpoint [Huihui-MoE-1B-A0.6B-SFT](https://huggingface.co/huihui-ai/Huihui-MoE-1B-A0.6B-SFT/tree/f6acce0d2cd27fb49bfae9deacebaa80e7bf3aa0).
The unmodified safetensors file has SHA-256
`0ef43b78252b8960cc6ba8ee75e7901a6098a702bc9e688d6f12a23432fceb11`.
The config selects three experts and top-1 in each of 28 layers. No extra
pruning, quantization or speculation was applied. The tokenizer serializes
fixed 1024-token training padding. The client disables padding and truncation
before encoding and supplies identical token IDs to both services.

Run `bash replays/evidence/agent-mix/bf16-matrix/routed/replay.sh BINARY MODEL NEW_DIR`
from the project root in the vLLM environment. The external adapter explicitly
selects vLLM 0.35.0's Triton MoE backend. The automatic FlashInfer build was
interrupted when the original padded workload proved invalid. These results
do not establish performance against the automatic backend. The test uses
a single RTX 5060 Ti, seed 20261217, four sessions, 1024 positions each,
BF16 weights and KV, FP32 accumulation and 16-token pages. The KV allocation
is 448 MiB. The 6144 MiB ceiling is checked against process-group GPU memory
sampled every 20 ms. Short-lived peaks may be missed.

Each order covers 32 prompts in eight bursts. The client alternates isolated
one-token and streamed 64-token requests. Input throughput includes service
overhead through the last first response. Decode throughput excludes tokens
already delivered while waiting for the other first responses. The strict
answer check compares text before EOS, with whitespace and comma normalization.
It rejects extra explanation even if the numeric answer is present.
The goal requires both orders to improve input throughput by 10%, decode by
15%, lose no previously correct answers and use no more peak GPU memory.

## Evidence directories

* `vllm-triton` contains the four-session decode implementation at `fe62fb4b`
  before packing independent prompts. Input throughput was 4802 and 4702
  tokens/s versus 7256 and 8936. MuxRT scored 13/32 and vLLM 14/32.
* `sglang` contains rejected SGLang 1.0.0 runs against that same worker.
  Every streamed output token in both orders was ID zero. A separate
  four-prompt probe with CUDA graphs disabled and the Triton MoE runner
  also returned only zeros. See the tied head audit below. Do not use this
  reference to qualify speed or accuracy.
* `packed` contains the worker at `d5a7e690` with independent BF16 prompt
  packing. All 32 streamed token sequences matched the previous worker
  exactly, including tokens after EOS, across all archived MuxRT runs.
* `rejected` preserves the first reverse pair. vLLM returned 785 in the
  one-token probe and 16 in the stream for copy/0. The checker rejected
  this pair. Both services were rerun once in reverse order for `packed`.

## Four concurrent requests

| Order | Engine | Input tokens/s | Decode tokens/s | Correct | Sampled peak MiB |
|---|---|---:|---:|---:|---:|
| vLLM first | vLLM | 6213.97 | 756.06 | 14/32 | 3104 |
| vLLM first | MuxRT | 11707.98 | 755.73 | 13/32 | 2884 |
| MuxRT first | vLLM | 7243.16 | 757.17 | 14/32 | 3104 |
| MuxRT first | MuxRT | 11779.55 | 761.01 | 13/32 | 2884 |

Input gains were 88.41% and 62.63%. Decode gains were -0.04% and +0.51%,
with both paired 95% intervals spanning zero. End-to-end gains were 3.65%
and 3.41%. Four answers differed before EOS. MuxRT lost copy/0 because the
digits came with extra prose. This loss also occurred before packing.
Both orders fail the decode and quality gates. The small panel and variable
reference timings limit extrapolation.

Separately, the synthetic head-dimension 64 all-expert test in
`extensions/dense-cuda/tests/routed.py` found a tie on the second token of
a short prompt. Transformers assigned BF16 logits of 1.0859375 to both
174 and 616 and selected 174. MuxRT selected 616 with FP32 readout.
The test checks maximal scores on that prompt with forced reference prefixes.
This does not establish the cause of the trained checkpoint discrepancy.

Verify the archive from the repository root with MODEL set to the checkpoint
directory. The command should report verified order and exit with status 1
for the failed targets.

```bash
python replays/benchmarks/native_stock/check_client_burst.py \
  replays/evidence/agent-mix/bf16-matrix/routed/packed "$MODEL" bf16 \
  --check-order --engine-target --isolate-first --width 4 --budget-mib 6144 \
  --seed 20261217 --sequence-profile extensions/dense-cuda/qk-moe/plugin.json
```

## Interleaved expert projections

`interleaved/abba` contains the old and new workers under the same harness,
in old/new and new/old order. The old worker is the packed build above.
The new worker at `f67df10c` interleaves output tiles across routes for up
to eight tokens and 64 routes. For one slot the down projection applies
the routing weight after rounding the projection to BF16. This keeps the
same scratch allocation. The direct and tile paths remain available.

| Order | Input tokens/s, old → new | Decode tokens/s, old → new | End-to-end tokens/s, old → new |
|---|---:|---:|---:|
| Old first | 11645.42 → 11568.02 | 751.75 → 812.92 | 728.40 → 785.29 |
| New first | 11547.84 → 11516.92 | 756.70 → 809.45 | 733.01 → 782.20 |

Both orders had identical output IDs for all 2048 streamed tokens and
2884 MiB sampled peak. Decode improved 8.14% and 6.97% against the previous
MuxRT build. Input throughput decreased 0.66% and 0.27%. The comparison
does not establish a gain against an external service.

`interleaved/rejected` retains the complete external comparison with the new
worker. In the forward order vLLM emitted 16 for the first isolated copy/0
request and 785 for the same request in the stream. In reverse order vLLM
emitted 16 in the stream. The native worker emitted 785 throughout. Running
the archive check with this directory must reject the forward pair. No
retries or score adjustments were made. The strict native score remains 13/32.

The follow-up in `interleaved/rms` compares the interleaved build with
direct BF16 writes from the FP32 RMS normalization kernel. Removing the
separate conversion launch preserved all output IDs and the sampled peak.
Decode changed from 809.84 to 813.19 tokens/s and from 813.58 to 813.20
tokens/s in reverse order. These measurements show no consistent decode
gain from the conversion change alone.

## Lossless BF16 expert reads

The optional CUDA path in `33a98742` packs gate, up and down during upload.
Set `"bf16_pack_experts": true` in the installed qk-moe plugin descriptor
before running the replay command above. Leave the prompt profile and
checkpoint unchanged. The measured worker digest starts with `74aae46c`.
The stock descriptor leaves packing disabled.

In `lossless/abba`, files a1, b1, b2 and a2 are consecutive launches of
the same client workload. A uses the previous worker and B enables packing.
All four runs returned the same 2,048 streamed token IDs, matched their
isolated probes and delivered zero early decode tokens. The sampled peak
was 2,884 MiB throughout. Packing retains the original device slots and
adds 11.8125 MiB in indices across 28 layers. Sampling does not resolve
every allocation.

| Run | Input tokens/s | Decode tokens/s | End-to-end tokens/s |
|---|---:|---:|---:|
| a1 | 11672.19 | 810.49 | 783.31 |
| b1 | 7667.14 | 890.24 | 833.92 |
| b2 | 7646.04 | 892.99 | 836.29 |
| a2 | 11635.69 | 812.42 | 785.47 |

The grouped prefill kernel decodes weights repeatedly across tiles. A
discarded experiment expanding the full layer into a shared 54 MiB buffer
reached 7521 and 7538 input tokens/s with a 2948 MiB sampled peak.

For the external comparison run the archive check above with
`routed/lossless/vllm` in place of `routed/packed`. The expected exit code
is 1. Both orders verified. The reference uses the explicit Triton backend.
The first vLLM run logged JIT activity during inference, so the large
end-to-end difference in that order should be treated cautiously.

| Order | Engine | Input tokens/s | Decode tokens/s | Correct | Peak MiB |
|---|---|---:|---:|---:|---:|
| vLLM first | vLLM | 9283.78 | 757.18 | 14/32 | 3310 |
| vLLM first | MuxRT | 7621.76 | 884.19 | 13/32 | 2884 |
| MuxRT first | vLLM | 7109.61 | 756.84 | 14/32 | 3104 |
| MuxRT first | MuxRT | 7667.36 | 882.73 | 13/32 | 2884 |

Decode cleared the 15% threshold in both orders. Input missed the 10%
threshold twice and the existing copy/0 accuracy gap remained.

## Sharing expert weights across route tiles

The CUDA plan at `7ec9fb72` uses the device L2 size and route density to
choose between one and up to four eight-row tiles per warp. A window can
contain multiple experts. Only consecutive tiles with the same expert
share fragments. This uses the existing table and projection workspace.

The two internal comparisons use the same model and client options as the
external replay. Each directory stores the older worker at `69155646` as
a and d and the new worker as b and c. Each comparison preserved all
2,048 streamed token IDs and the 2,884 MiB sampled peak across its four runs.
The default descriptor uses plain BF16. The packed comparison enables
`bf16_pack_experts` on both workers. Throughput gains pool both orders.

| Descriptor | Input tokens/s a → b | Input tokens/s d → c | Input gain | Decode gain | End-to-end gain |
|---|---:|---:|---:|---:|---:|
| Default | 11381.09 → 12959.42 | 11599.96 → 12909.98 | 12.58% | −0.40% | 0.24% |
| Packed | 7694.73 → 12127.99 | 7717.89 → 12033.45 | 56.76% | 0.22% | 3.16% |

Verify with the checkpoint directory in MODEL from the repository root.

```bash
root=replays/evidence/agent-mix/bf16-matrix/routed/route-tiles
profile=extensions/dense-cuda/qk-moe/plugin.json
for mode in default packed; do
  python replays/benchmarks/native_stock/check_native_burst.py \
    "$root/$mode" "$MODEL" "$profile" --budget 6144 --seed 20261217
done
python replays/benchmarks/native_stock/check_client_burst.py \
  "$root/vllm" "$MODEL" bf16 --check-order --engine-target --isolate-first \
  --width 4 --budget-mib 6144 --seed 20261217 --sequence-profile "$profile"
```

The external replay uses the packed worker and the same explicit Triton
backend in vLLM 0.35.0. The last command verifies both orders and exits
with status 1 for the quality failure. No measurements were removed.

| Order | Engine | Input tokens/s | Decode tokens/s | End-to-end tokens/s | Correct | Peak MiB |
|---|---|---:|---:|---:|---:|---:|
| vLLM first | vLLM | 2552.10 | 756.50 | 706.66 | 14/32 | 3104 |
| vLLM first | MuxRT | 11839.29 | 874.73 | 843.43 | 13/32 | 2884 |
| MuxRT first | vLLM | 7531.85 | 758.13 | 714.02 | 14/32 | 3104 |
| MuxRT first | MuxRT | 11918.58 | 875.22 | 843.42 | 13/32 | 2884 |

The first isolated vLLM burst took 428.76 ms, compared with 16.22–30.95 ms
for the remaining seven. This inflates the first input gain of 363.90%.
Omitting any single paired burst leaves at least 36.42% input gain in this
order. In reverse order the full input gain was 58.24%. Decode gains were
15.63% and 15.45%. Both paired 95% intervals include values below 15%.
Both runs still lost copy/0. The optional storage mode remains off by
default. These measurements do not qualify the default descriptor or
other models against either external engine.

## Paged output precision

The earlier paged runs selected tokens from FP32 scores. The vLLM runtime
receipt reports a BF16 head. In vLLM 0.35.0, the default projection in
`model_executor/layers/logits_processor.py` (`LogitsProcessor._apply_head`)
uses the model dtype when the configured head and hidden-state types match.
The reference is used only for comparison. The native worker at `2215d3e9`
can now round vocabulary scores once after FP32 accumulation, before
sampling or argmax. No changes were made to weights, router scores, prompts,
stop conditions or answer matching. The official comparison now requires
an explicit BF16 paged logits receipt for this reference. Older records
without the field remain available for diagnostics.

The first panel was used to investigate the earlier copy/0 failure. In a
separate diagnostic build, rounding just the output scores recovered the
missing answer. Rounding Q/K normalization and rotation also recovered it.
The experiment does not isolate one unique cause. Only the output change
was enabled for the following measurements, with the existing lossless
expert storage option. The second seed was run without tuning the settings.
The two panels share no tokenized prompts. They use the same task families.

| Seed | First service | Input tokens/s vLLM → MuxRT | Decode tokens/s vLLM → MuxRT | Input gain | Decode gain | Correct on both |
|---|---|---:|---:|---:|---:|---:|
| 20261217 | vLLM | 8308.23 → 11926.25 | 758.27 → 885.95 | 43.55% | 16.84% | 14/32 |
| 20261217 | MuxRT | 7799.45 → 12211.31 | 756.97 → 905.11 | 56.57% | 19.57% | 14/32 |
| 20261231 | vLLM | 8260.07 → 11975.44 | 758.85 → 879.44 | 44.98% | 15.89% | 16/32 |
| 20261231 | MuxRT | 8253.47 → 11850.02 | 756.42 → 887.31 | 43.58% | 17.30% | 16/32 |

All four comparisons preserved the reference's set of correct answers.
Before EOS, two outputs per order differed on the initial panel and one
per order on the second. The sampled GPU peaks were 2,884 MiB for MuxRT
and 3,104 MiB for vLLM. The narrowest decode margin had a paired 95%
interval of 15.02–16.69%. The results cover one checkpoint, one GPU and
the explicit vLLM Triton backend. No SGLang result is claimed.

To verify both archives and the common worker and descriptor, run from
the repository root with MODEL pointing to the checkpoint.

```bash
root=replays/evidence/agent-mix/bf16-matrix/routed
PYTHONPATH="replays/benchmarks/native_stock:$PWD" python "$root/bf16-logits/verify.py" "$MODEL"
```

For a live run build the CUDA worker with the usual release options and
set `paged_logits_dtype` to `"BF16"` and `bf16_pack_experts` to `true` in
the installed qk-moe descriptor before import. The archived descriptor
includes the four sessions recorded by import. Run the two commands with
fresh output directories.

```bash
bash "$root/replay.sh" "$BINARY" "$MODEL" "$OUT/initial" 20261217
bash "$root/replay.sh" "$BINARY" "$MODEL" "$OUT/second" 20261231
```

### Synthetic counterexample

The default FP32 score path still passes all eight combinations in
`extensions/dense-cuda/tests/routed.py`. Run that test against the optional
BF16 configuration to reproduce a failure. In the seeded all-expert
fixture with 64-dimensional heads, two sessions and a six-token prompt,
the third token changed from 726 to 194 after the common prefix 545, 800.
The reference scores were 1.0625 and 1.0546875 respectively, so this was
not a reference tie. Rounding the final normalized input as well in a
diagnostic build did not fix it. The 128-wide expert intermediate dimension
is ineligible for lossless packing. Neither optional setting is a default.

### Checkpoint reload audit

The six-token discrepancy above depends on the reference's nonpersistent
RoPE frequency buffer. With Transformers 5.25.1, calling `.bfloat16()` on
the whole random model casts that buffer to BF16. The exported file contains
no frequency tensor. Loading the checkpoint via `from_pretrained` in BF16
reconstructs it in FP32. Every serialized parameter matched in value and
dtype in all four fixtures. Replacing only the generated reference's
frequency buffer with the FP32 frequencies computed from its config
reproduced the reloaded token choices across all 20 prompts.

Run `python extensions/dense-cuda/tests/routed.py "$BINARY" --audit-reload`
with each descriptor. The expected status is 1 for both. The following
counts include both two- and four-session configurations, five prompts
per configuration and four fixture variants. Each comparison uses the
original strict ID criterion or the existing short replay check.

| Output policy | Mismatches against generated fixture | Mismatches against disk reload |
|---|---:|---:|
| FP32 | 0/40 | 8/40 |
| BF16 | 2/40 | 6/40 |

For the six-token prompt the reloaded model gives both 194 and 726 a
score of 1.0625 and picks 194. BF16 output matches that sequence. The
other three distinct mismatches against the reloaded reference also
start with tied maxima for both session capacities. The reference picks
56 over 847 on a 97-token prompt, 342 over 585 on a 1018-token prompt,
and 109 over 740 on a 15-token prompt. These are reference scores.
The audit does not establish that native scores were tied or that later
scores match. Both reference checks remain active in the audit.

### Tied head audit and explicit BF16 baseline

This checkpoint ties the vocabulary projection to the input embedding and
omits the duplicate tensor. The [untimed probe](bf16-logits/explicit/omitted-head.jsonl)
found unequal resident tensors in SGLang 1.0.0 and eight zero output IDs.
The installed Qwen3 MoE loader constructed a separate projection. To control
for loading, serialize the embedding bytes again under `lm_head.weight`.
Use that same file for **both** engines. The SGLang adapter verifies equality
on device before timing. No runner or tokenizer patch is required.

From the repository root with the benchmark dependencies installed, use
a fresh destination for EXPLICIT. The last two commands deliberately exit
nonzero for the archived worker preceding compact grouping.

```sh
bench=replays/benchmarks/native_stock
archive=replays/evidence/agent-mix/bf16-matrix/routed/bf16-logits
export PYTHONPATH="$PWD/$bench:$PWD:${PYTHONPATH:-}"
python "$bench/materialize_tied_head.py" "$MODEL" "$EXPLICIT"
python "$archive/verify.py" "$EXPLICIT" --explicit sglang
python "$archive/verify.py" "$EXPLICIT" --explicit vllm
```

Use `replay.sh BINARY EXPLICIT NEW_DIRECTORY SEED sglang` or
`vllm-explicit` for fresh measurements with the same installed options.
Both references and MuxRT consumed SHA-256
`7e1644080a64ed2c6f13fc1cfd426f2a4698ab2d053538924c62ed012f1f0f33`.
The table gives forward / reverse gains in percent on four simultaneous
requests. Scores count correct tasks out of 32.

| Reference | Seed | Prefill | Decode | MuxRT / reference |
|---|---|---|---|---|
| SGLang 1.0.0 | 20261217 | 13.60 / 19.94 | 45.78 / 47.38 | 14 / 13 |
| SGLang 1.0.0 | 20261231 | 50.73 / 4.80 | 47.24 / 46.95 | 16 / 16 |
| vLLM 0.35.0 Triton | 20261217 | rejected | rejected | isolated and streamed first tokens disagree |
| vLLM 0.35.0 Triton | 20261231 | 66.85 / 54.86 | 16.26 / 17.68 | 16 / 16 |

No valid order lost a reference answer. Three SGLang prefill intervals
include zero and one point estimate misses +10%. The rejected vLLM run
remains in the archive. The earlier implicit-head vLLM results apply
only to their original file.

### Compact CUDA grouping and BF16 attention output

Worker `51668733` starts groups on expert boundaries and skips a zero
correction for the output projection of BF16 paged attention. The latter
also applies to dense layers. With the variables above run
`python "$archive/verify.py" "$EXPLICIT" --compact` on the measurement GPU.
The [ABBA records](bf16-logits/compact/abba) compare both changes together
to the previous worker on seed 20261231. All 32 generated sequences matched
in all four runs. Pooled prefill increased 4.58%, decode 0.04% and total
throughput 0.20%. Each process peaked at a sampled 2884 MiB.

The [two fresh SGLang panels](bf16-logits/compact) used the same compact
worker, opt-in BF16 logits, lossless expert storage, four sessions and a
6144 MiB process budget on an RTX 5060 Ti. Gains below are percentages
versus SGLang 1.0.0, with paired 95% intervals for prefill.

| Seed | Order | Prefill | Decode | End to end |
|---|---|---|---|---|
| 20261217 | reference first | 28.11 [3.15, 53.04] | 46.12 | 44.86 |
| 20261217 | native first | 50.78 [35.38, 59.88] | 46.64 | 45.29 |
| 20261231 | reference first | 27.70 [5.02, 49.95] | 46.40 | 46.42 |
| 20261231 | native first | 63.96 [61.10, 67.32] | 46.96 | 47.54 |

All four point estimates pass. Both reference-first prefill intervals
extend below +10%. Launch order matters, so use the native ABBA comparison
to estimate the incremental change. Sampled peaks were 2884 vs 4182 MiB.
The first panel gained copy/5 and the second tied with no lost answer
in either order. These short tasks give limited quality coverage.
The synthetic precision regression still prevents a default change.
