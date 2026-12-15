# Matched Qwen3-4B experiment

This comparison is specific to the [experimental graph worker](../bf16-output/README.md)
and vLLM 0.35.0. Both used the same RTX 5060 Ti, driver and model directory.
The native deployment is identified by the SHA-256 of the actual imported
worker in the archived phase run. The rc20 CLI version alone cannot identify
a build. The default FP32 KV worker fails this comparison.

## Controls

* The [checkpoint report](checkpoint.json) covers 398 BF16 tensors, 36 layers,
  hidden width 2560, MLP width 9728, 32 query heads and eight KV heads of
  width 128. All JSON and safetensors hashes match the original reference.
  The two engines load the full model without additional pruning, a draft
  model, quantized projections or adapters. Native vocabulary packing is
  reversible. Both receive identical prompt token IDs directly.
* Native source at 80eb3587 plus the graph patches in the linked replay
  provides the reviewed profile. The BF16 checkpoint reader validates
  each expected matrix. The decoder reserves two bytes per K and V element,
  uses single-term BF16 projection inputs with FP32 accumulation, rounds
  output logits to BF16 and emits a single greedy token per generation
  step. It retains intermediate residuals in FP32 across fused operations.
  No prompt cache is shared across requests.
* vLLM reports resolved model, head and KV dtypes from the loaded engine.
  Its runtime reports no speculative or quantization configuration and
  prefix caching disabled. The benchmark validates one output token per
  event. Both engines use a single GPU, two 1024-token slots, 288 MiB of
  KV storage, 128 pages of 16 tokens each and one outstanding request.
  Batch sizes and request lengths fit a single prefill step. Temperature
  is zero and EOS does not truncate the 64 generated tokens.
* Model and KV precision are matched. Internal rounding, intermediate
  types and reduction order can differ. The audit does not certify every
  instruction's accumulation precision inside compiled vLLM kernels.
  Accuracy is checked independently. Timing alone cannot establish a win.

## Protocol

The primary run used fresh processes in native, external, external,
native order. Each did a warmup and one pass over 16 fixed prompts.
The diagnostic run under `default/` used the opposite order, with
vLLM's default 64-token pages at the same total capacity. The GPU UUID
is hashed before archiving. Native intervals begin at request acceptance.
External intervals begin before add_request. Client timing includes the
whole pipe round trip. Two runs per engine cannot establish a robust lead.

## Measurements

| Page tokens (native / vLLM) | Engine | Prompt tok/s | Decode tok/s | Client output tok/s |
|---|---|---:|---:|---:|
| 16 / 16 | MuxRT graph | 4234.91 | 50.32 | 49.75 |
| 16 / 16 | vLLM | 4146.64 | 48.62 | 48.10 |
| 16 / 64 | MuxRT graph | 4227.41 | 50.37 | 49.79 |
| 16 / 64 | vLLM | 4206.03 | 48.62 | 48.12 |

The matched gains were 2.13%, 3.49% and 3.43%. The diagnostic prompt
difference was only 0.51%. The paired runs changed both order and page
width, so the difference between experiments cannot be attributed solely
to page width.

The accuracy replay used the same 16-token pages. vLLM was rerun on
all four 384-question development panels. The graph responses are from
the same previously measured binary and files. First-token scores in
plain A, prefixed A, plain B and prefixed B order were 138, 169, 155,
179 for MuxRT and 138, 168, 155, 181 for vLLM. Invalid tokens count as
misses. **The fourth panel fails the quality gate.** No release promotion.

## Audit

From the repository root run the following with Python, numpy and
tokenizers. Supply the original checkpoint to rehash local files.
The second command must reject these results.

```sh
t=replays/benchmarks/native_stock
z=replays/evidence/agent-mix/matched-bf16
python3 "$t/check_matched_bf16.py" "$z" --model "$BF16"
python3 "$t/check_matched_bf16.py" "$z" --require-win
python3 "$t/test_matched_bf16.py"
```

For fresh measurements run `bash "$z/replay.sh"` with absolute paths in
NATIVE (the reviewed graph deployment CLI), VLLM_PYTHON, BF16, PANELS
and OUT (an empty folder). The checker expects the archived folder
layout with sibling references and checkpoint report. Rebuilt workers
with new hashes require an independent profile review.
