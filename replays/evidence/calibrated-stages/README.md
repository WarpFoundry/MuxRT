# BF16 layout calibration and an independent holdout

RTX 5060 Ti, driver 595.112.07. The checkpoint is unpruned Qwen3-0.6B.
The [protocol](../../../docs/native-comparison.md#calibrated-archive-stage-check)
uses four concurrent sequences, BF16 weights and KV, no prefix reuse,
greedy 64-token streams without speculation and separate one-token bursts.
Each comparison has two process orders and eight measured bursts per order.
The prefill proxy counts input through the last isolated first output.
Process-group memory is sampled every 20 ms and may miss transient peaks.

All runs use a stock package built with the CUDA 13 toolkit, four sessions
and explicit cross-profile calibration. MuxRT uses reference storage for
local checkpoint files. Reference clients used Torch 2.14.0+cu130, vLLM
0.35.0 and SGLang 1.0.0. The vLLM client logged a FlashInfer sampler
fallback. The runtime receipts record the resolved backends. The 2304
and 6144 MiB budgets follow the [initial stock comparison](../installed-stages/summary.json).
Do not pool results across budgets. The reference peaks are sampled,
whereas MuxRT also plans to the specified limit.

* [modal](modal/summary.json) used 886748d8 and the earliest first output
  within 2% of fastest completion. Both throughput phases passed against
  both references. Peak memory failed the reversed vLLM comparison at
  2094 versus 2018 MiB. Its first vLLM launch used 2232 MiB.
* [memory](memory/summary.json) used 8a4179a8 with the same 2% calibration
  band and the lowest resident charge. The limit in the release check
  remains zero regression. This test followed inspection of the first
  panel's failure. It uses the same seed 408024.
* [holdout](holdout/summary.json) retained both calibrated deployments and
  reused their timing caches unchanged. Only the input seed changed to
  20261221. Its 32 prompts are disjoint from the first 32 and from the
  four calibration prompts (94724631). No retuning used holdout results.

Both memory runs selected the single-copy profile. At 2304 MiB the plan
used no additional layout, reserving 1909 MiB resident. At 6144 MiB the
plan selected prefill-measured-256-28 with 2245 MiB resident. These grants
are distinct from sampled process usage. Reference compilation caches
were reused. This comparison covers warmed service measurements only.

| Panel | Reference | Input gain | Decode gain | Overall gain | Peak MiB native / reference |
| --- | --- | --- | --- | --- | --- |
| First | vLLM | 43.91% / 66.01% | 9.47% / 9.88% | 12.74% / 11.10% | 1742 / 2018 |
| First | SGLang | 45.73% / 64.37% | 5.48% / 11.23% | 6.22% / 12.41% | 2062 / 2884 |
| Holdout | vLLM | 34.19% / 48.71% | 10.52% / 8.06% | 10.95% / 9.16% | 1742 / 2018 |
| Holdout | SGLang | 49.48% / 51.73% | 8.62% / 5.03% | 9.54% / 6.42% | 2062 / 2884 |

Each cell lists reference-first then native-first. All engines retained
the same correct answers (17/32 first, 18/32 holdout). Before EOS the
first panel matched exactly. On the holdout both sides missed sort/4
where native and vLLM differed and sort/2 where native and SGLang differed.
All native token streams matched across orders and budgets per panel.
The evidence covers one checkpoint, device and concurrency level. It
does not qualify the untuned default or other modalities.

## Verify the archived trials

From the MuxRT root with the original tarballs in DIST and the same local
checkpoint, use the reference Python environment with tokenizers. The
modal command must report a failed gate (exit 1). The others must pass.

```bash
r=replays/evidence/calibrated-stages
check=replays/benchmarks/native_stock/check_bf16_release.py
case_args=(--case "$HOME/models/Qwen3-0.6B" extensions/dense-cuda/qk-norm/plugin.json 6144 2304)
python3 "$check" "$r/modal" "${case_args[@]}" --seed 408024 \
  --calibrated-archive "$DIST/muxrt-modal-linux-x86_64.tar.gz"
archive=(--calibrated-archive "$DIST/muxrt-memory-linux-x86_64.tar.gz" --prefer-memory)
python3 "$check" "$r/memory" "${case_args[@]}" "${archive[@]}" --seed 408024
python3 "$check" "$r/holdout" "${case_args[@]}" "${archive[@]}" --seed 20261221 --frozen-from "$r/memory"
```

## Second architecture and prior answers

The [combined audit](memory/multi.json) uses the first panel above and the
same installed memory archive. SmolLM2-1.7B-Instruct used the plain profile.
The 4600 MiB budget admits the smaller profile only. Its calibration compares
layouts within that profile. The 5328 MiB budget permits both profiles.
Declare any single-profile pair explicitly before auditing. Missing comparisons
in other calibrated pairs still fail validation.

| Reference | Prefill gain | Decode gain | Peak MiB native / reference |
| --- | --- | --- | --- |
| vLLM | 14.72% / 17.59% | 17.15% / 17.83% | 3790 / 4568 and 3790 / 4548 |
| SGLang | 11.51% / 15.26% | 15.01% / 14.96% | 3790 / 5328 both orders |

On seed 408024 all sides solved the same 17 of 32 tasks. Both frozen native
deployments also retained all 19 historical vLLM answers and all 18 SGLang
answers on seed 20261218, including the previously missed vLLM copy/6.
Only answers were compared across dates. The second architecture has no
separate fresh holdout here. These results measure calibrated checkpoint
serving and do not establish performance of an external graph optimizer.

Run after setting the shell variables above.

```bash
name=SmolLM2-1.7B-Instruct
old=replays/evidence/agent-mix/bf16-matrix/alternate/paired-release
python3 "$check" "$r/memory" "${case_args[@]}" "${archive[@]}" --seed 408024 \
  --case "$HOME/models/$name" extensions/dense-cuda/plain/plugin.json 5328 4600 \
  --single-profile-case "$name" vllm \
  --history "$name" vllm "$old/vllm/$name" 20261218 \
  --history "$name" sglang "$old/sglang/$name" 20261218
```
