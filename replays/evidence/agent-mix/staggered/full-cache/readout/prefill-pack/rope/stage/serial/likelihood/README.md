# Qwen3-4B answer likelihood on RTX 5060 Ti

Each engine receives the same prompt and canonical answer prefix for each
next-token query. The two 64-prompt panels share 16 lookups. Excluding
repeats leaves 112 prompts and 1,611 positions. We score answer tokens
only, without an end marker. Each request starts independently, generates
one greedy token and has prefix caching and speculation disabled. Each
pair uses the same unmodified checkpoint, tokenizer, BF16 KV and head.
BF16 uses full reductions on both sides. NVFP4 uses the compressed
checkpoint and the recorded default vLLM reduction setting.

| Default original build | Correct targets / 1,659 | Mean NLL | Answer perplexity | Unique prompts only, perplexity |
| --- | ---: | ---: | ---: | ---: |
| BF16, both engines | 1,630 | 0.184443 | 1.202549 | 1.192586 |
| NVFP4, both engines | 1,592 | 0.492437 | 1.636298 | 1.478114 |

All top tokens agree within each pair. The first token also matches
each recorded mixed MuxRT request. MuxRT copies the final vocabulary
scores from a private worker build and normalizes on the host in FP64.
vLLM returns target and winner log probabilities. The largest absolute
difference was 9.93e-7 or less for BF16 and 1.02e-6 or less for NVFP4.
The replay checks both log probabilities within 1e-5 and exact winner IDs.
Rows store winner, target, target NLL and winner NLL.

These are token-weighted measurements on specific tasks. Forced prefixes
exclude accumulated generation errors. Keep the mixed free-generation
[quality gate](../packed/README.md) and speed runs separate.

## Reproduction

From the repository root, set BF and FP to the respective local checkpoints,
CLI to the built executable, PY to Python with numpy and tokenizers, and
OM to the vLLM 0.35 environment. Use the original compilation cache for
each vLLM run. The scoring worker is built outside the checkout.

```sh
T=replays/benchmarks/native_stock
work=$(mktemp -d)
"$PY" "$T/answer_likelihood.py" "$CLI" "$work/scores" --build
mkdir "$work/full"
cp -a "$work/scores"/bin "$work/scores"/plugins "$work/full/"
sed -i '2i\  "bf16_reduction": "full",' "$work/full/plugins/qk-norm/plugin.json"
"$PY" "$T/answer_likelihood.py" "$BF" "$work/bf16-native.json" --native "$work/full/bin/muxrt"
"$OM" "$T/answer_likelihood.py" "$BF" "$work/bf16-stock.json" --vllm full
"$PY" "$T/answer_likelihood.py" "$FP" "$work/nvfp4-native.json" --native "$work/scores/bin/muxrt"
"$OM" "$T/answer_likelihood.py" "$FP" "$work/nvfp4-stock.json" --vllm observe
"$PY" "$T/check_answer_likelihood.py" bf16 "$BF"
"$PY" "$T/check_answer_likelihood.py" nvfp4 "$FP"
```

The last two commands check the archived gzip receipts. For a new run,
compress each JSON under the corresponding name in a separate checkout.

## NVFP4 sensitivity to compilation and prefill budget

The two vLLM cache roots retain their original names, original and fresh.
All six AOT artifact digests and RMS metadata match the corresponding
mixed quality runs. For each budget the native trace checks cumulative
cached tokens at each balanced prefill step when a limit is requested.
The vLLM budget limits total scheduled tokens. Actual chunk boundaries
may differ. Default means an unsplit native prompt and a 2,048-token
vLLM budget.

MuxRT returned identical rows across all three budgets. Each row below
compares vLLM with MuxRT at the corresponding budget. The last two
columns count positions where only one engine picked the target.

| vLLM build | Budget | vLLM correct | vLLM perplexity | Different winners | MuxRT only | vLLM only |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original | Default | 1592 | 1.636298 | 0 | 0 | 0 |
| Original | 128 | 1592 | 1.636298 | 0 | 0 | 0 |
| Original | 320 | 1588 | 1.715454 | 25 | 6 | 2 |
| Fresh | Default | 1592 | 1.665583 | 4 | 1 | 1 |
| Fresh | 128 | 1594 | 1.579278 | 36 | 6 | 8 |
| Fresh | 320 | 1588 | 1.715454 | 25 | 6 | 2 |

The six mixed misses also occur as standalone first-target misses
against the corresponding controls. Both 320-budget vLLM runs change
three first tokens relative to mixed generation. Other runs change
none. These comparisons do not isolate a particular kernel as the
cause. The fresh 128 control has both more correct targets and lower
perplexity than MuxRT. The quality gate stays open.

Repeat the NVFP4 commands with --cap 128 and --cap 320. For vLLM use
each VLLM_CACHE_ROOT with all three budgets, capturing stdout and stderr
together. Record each profile with the matching log, cache and raw JSON.

```sh
"$OM" "$T/answer_likelihood.py" "$FP" "$work/run.json" --vllm observe --cap 128 >"$work/run.log" 2>&1
"$PY" "$T/nvfp4_profile.py" "$work/run.log" "$VLLM_CACHE_ROOT" "$work/run.json" >"$work/profile.json"
"$PY" "$T/check_likelihood_caps.py" "$FP"
```

The final command verifies the archived profiles, run hashes, matching
configurations and native chunk invariance, then reports differences.
