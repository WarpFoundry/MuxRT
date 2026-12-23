# Speculative decoding qualification

These measurements and design options are historical. See the [current comparison reports](../replays/README.md) for the BF16 decoder.

The [multi-model qualification](../replays/evidence/speculative-decode/README.md) compares the newest measured configurations against the fastest official candidate on each matched panel. The experiment-specific comparisons below retain their original reference decoders.

All measurements in this report use one RTX 5060 Ti with 16 GiB, one request in flight and greedy decoding. A timed MuxRT request goes through the service socket, scheduler and resident model worker. Each upstream implementation runs independently with the same local checkpoints and rendered prompt IDs. The original end-to-end rates include prefill and output delivery. The decode-only section uses a separate first-token clock. A result applies to the stated checkpoint, proposal policy, precision, implementation and workload. A paper's results on different hardware and concurrency require a separate comparison.

## Fivefold decode milestone

The following runs time the interval following the first generated token until the complete output is available. Each model ran serially at batch one on the frozen 14-prompt upstream panel with three passes and natural EOS up to 64 tokens. Each arm returned 2,646 post-prefill tokens. The target and draft retain all layers, channels and vocabulary rows. Rates are aggregated decode tokens/s.

| Target and precision | MuxRT configuration | Official ordinary | Official DSpark | MuxRT | Ratio to official DSpark | Whole outputs equal to official DSpark |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-4B BF16 | Eager verifier with four rounds per scheduling slice | 42.88 | 165.69 | 174.63 | 1.05× | 42/42 |
| Qwen3-4B BF16 | Graph verifier, W4A16 draft MLP and draft vocabulary | 42.88 | 165.69 | 184.07 | 1.11× | 42/42 |
| Qwen3-4B full-width W4A16 target MLP | Graph verifier, BF16 draft | 68.74 | 212.90 | 225.35 | 1.06× | 42/42 |
| Qwen3-8B-FP8 | Shared target input quantization with four rounds per slice | 27.08 | 106.22 | 117.63 | 1.11× | 42/42 |
| Qwen3-8B-FP8 | Packed FP8 QKV and gate/up, original weight codes and scales | 27.08 | 106.22 | 130.08 | 1.22× | 42/42 |
| Qwen3-8B-FP8 | Packed FP8 QKV and gate/up plus W4A16 draft MLP and vocabulary | 27.08 | 106.22 | 146.75 | 1.38× | 42/42 |

The W4A16 target arm changes the target weights' numerical representation. Its 225.35 tok/s is 5.26× the ordinary BF16 rate, but its sequences diverged from the official BF16 DSpark result in all 42 requests. Matched W4A16 ordinary generation reached 68.74 tok/s and the independent DSpark evaluator using the exact same W4A16 target reached 212.90. For the W4A16 **draft-only** arm, the target stayed BF16 and 21/42 outputs also matched independent BF16 ordinary generation. The 95% paired prompt interval for its throughput ratio to official BF16 DSpark was 1.067–1.155. These checkpoint runs fall below the 5× official speculative decode requirement.

A separate eager BF16 instrumented pass measured 164 rounds. Target verification averaged 24.37 ms per round; draft proposal averaged 5.95 ms, including 3.46 ms in the draft body and 1.86 ms in the vocabulary projection. At 5.38 committed tokens per round, reaching the 4B BF16 goal of 828.46 tok/s would require an average of 6.49 ms per round. The CUDA-event experiment used the packaged model directly for attribution; throughput rows above come from actual MuxRT service calls. [BF16 request traces](../replays/evidence/dspark-qwen3-4b/decode/bf16/report.json) · [Matched W4A16 traces](../replays/evidence/dspark-qwen3-4b/decode/w4a16/report.json) · [FP8 traces](../replays/evidence/dspark-qwen3-8b-fp8/decode/report.json) · [Round timings](../replays/evidence/dspark-qwen3-4b/decode/round-phases.json)

The combined 8B package kept the official FP8 target checkpoint intact and reached 5.42× its ordinary Transformers decode rate and 1.38× the independently executed official DSpark rate. It matched the official speculative tokens on 42/42 requests and ordinary decoding on 27/42. The 95% paired-prompt interval for the ratio to ordinary decoding was 4.75–6.06 and the interval against official speculation was 1.34–1.42. A separate deployed chat with message history used the checkpoint's template. Both profiles returned the same three tokens for “Mars” and EOS; the speculative profile accepted two draft tokens. The shipped eager package ran with its operator sources bundled and the AxonMill checkout absent from the worker import path. [Chat receipt](../replays/evidence/dspark-qwen3-8b-fp8/decode/chat.json) · [Package recipe](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/dspark/README.md)

On the 32 held-out prompts with a 256-token cap and natural EOS, the same 8B configuration delivered 82.35 tok/s, versus 59.78 for official DSpark and 26.85 for ordinary generation. Its advantage over official speculation held at 1.38× (paired 95% interval 1.35–1.41), while its advantage over ordinary generation fell to 3.07×. The 5× speculative threshold for this workload is 298.90 tok/s. MuxRT matched 46/64 official speculative sequences and 28/64 ordinary sequences. The official speculative and ordinary implementations also matched on 28/64. [Held-out traces](../replays/evidence/dspark-qwen3-8b-fp8/decode/heldout/report.json) · [Reference answer spot checks](../replays/evidence/dspark-qwen3-8b-fp8/decode/heldout/answer-checks.json)

| Held-out source (8 prompts, 2 passes each) | Official DSpark tok/s | MuxRT tok/s | Exact outputs vs DSpark | MuxRT decode tokens per verification |
| --- | ---: | ---: | ---: | ---: |
| MMLU-Pro | 109.6 | 149.7 | 14/16 | 5.54 |
| MBPP | 111.6 | 154.2 | 16/16 | 5.76 |
| CMRC2018 | 64.5 | 85.1 | 16/16 | 3.19 |
| CrossWOZ | 39.7 | 55.0 | 0/16 | 2.00 |

Restoring the BF16 draft while keeping the same packed FP8 target restored **64/64** complete held-out sequences, including every multi-turn dialogue. This version delivered 72.85 tok/s (1.22× official DSpark, 95% paired interval 1.214–1.222) and 130.08 tok/s with 42/42 exact sequences on the short panel. With the same BF16 draft and ungrouped target projections sharing their input quantization, MuxRT delivered 65.06 tok/s and also matched 64/64 sequences. Packing the projections raised throughput by 12.0% at the same observed fidelity. The W4A16 draft improves throughput at the cost of sequence agreement on the held-out workload. To reproduce the BF16 draft profile, stage the packed target with the draft checkpoint and omit the draft overlay options in the package recipe.

Before packing the draft, instrumented target verification averaged 29.49 ms per round and draft proposal took 9.58 ms. [8B proposal and verification timing](../replays/evidence/dspark-qwen3-8b-fp8/decode/round-phases.json)

On 32 separate mixed-domain prompts with natural EOS and a 256-token cap, the BF16 4B target with W4A16 draft measured 99.96 tok/s, versus 92.99 for official BF16 DSpark and 42.65 for official ordinary generation. The two speculative arms both generated 8,504 post-prefill tokens in 64 requests, but only 52/64 complete outputs agreed. The paired throughput ratio was 1.075 (95% interval 1.039–1.104). [Held-out timings and full outputs](../replays/evidence/dspark-qwen3-4b/decode/heldout/report.json)

A control with the BF16 draft on the same graph produced the **same 64/64 outputs** as the W4A16 draft. Switching the target back to eager verification reproduced all 64 official sequences at 97.18 tok/s. The fixed target verification path accounts for the observed sequence differences in this comparison. With an eager BF16 target and a W4A16 draft, throughput rose to 102.33 tok/s and 54/64 outputs matched official DSpark. On the short panel that combination delivered 182.00 tok/s with 39/42 exact outputs. The eager BF16 target and BF16 draft reproduced every official output on both panels. Among the 16 held-out questions with stored reference answers, every arm gave a matching final choice for 3/8 MMLU-Pro questions and an exact normalized answer for 0/8 CMRC2018 questions. The other five multiple-choice responses lacked a parseable final choice within the generation budget. [Per-question scores](../replays/evidence/dspark-qwen3-4b/decode/heldout/answer-checks.json)

For first-generation DFlash on the 16-prompt mixed panel, the independent SGLang 0.5.23 stream delivered 97.53 decode tok/s; the authors' loop with native time statistics delivered 84.52. The MuxRT dense residual profile delivered 89.87, rising to 91.59 with full-width W4A16 draft MLPs. Packing an additional independent copy of the tied vocabulary for use by the draft delivered 92.57 tok/s. All three MuxRT outputs agreed in 48/48 requests, with 33/48 matching SGLang. The ordinary author loop delivered 42.86. Every SGLang request used a new cache namespace, reported zero cached prompt tokens and yielded its first token individually. [DFlash decode traces](../replays/evidence/dflash-decode/qwen3-4b/report.json)

The Qwen3-8B-FP8 target ran with the published block-16 DFlash draft on the same 16-prompt mixed workload with three repeats. The independent SGLang 0.5.23 server delivered 92.66 decode tok/s, the authors' Transformers loop delivered 78.34 and their width-one loop delivered 34.35. The MuxRT eager verifier with packed FP8 target projections delivered **79.15 tok/s** (0.85× SGLang, 95% paired interval 0.83–0.89). It reproduced 48/48 author sequences, 24/48 SGLang sequences and 21/48 ordinary sequences. SGLang also agreed with the author loop on 24/48. The service delivered 3,024 post-first tokens in 1,128 verifications, or 2.68 tokens per verification at 33.87 ms each. It delivered 6.30 tokens per verification on code and 1.73 on multi-turn dialogue. A separate fixed CUDA graph configuration failed its startup probe after an allocator warning about freeing a captured allocation. That graph attempt produced no timings. [Paired DFlash decode traces](../replays/evidence/dflash-decode/qwen3-8b-fp8/report.json) · [Runtime settings and startup receipts](../replays/evidence/dflash-decode/qwen3-8b-fp8/runtime.json)

The FP8 graph failure was traced to the Triton launcher's device-pointer lookup during capture. Its QKV input and output now use fixed device buffers reserved for the speculative plan. Three successive replays with different activations produced bitwise-equal outputs to eager FP8 projection under the async allocator. A second issue retained a request's KV through a reference cycle in the fused verifier's prefill callback. Eliminating the cycle allowed all 16 warmups and 48 timed requests to finish with the same 12,928 MiB device grant.

| Qwen3-8B-FP8 DFlash, 16 mixed prompts × 3 | Decode tok/s | Exact vs author | Exact vs SGLang |
| --- | ---: | ---: | ---: |
| SGLang 0.5.23 | 92.66 | 24/48 | 48/48 |
| Author Transformers loop | 78.34 | 48/48 | 24/48 |
| MuxRT resident target graph | 79.54 | 48/48 | 24/48 |
| Same graph, short target tails padded to width 16 | 79.64 | 48/48 | 24/48 |
| Same graph and padding, W4A16 draft MLPs and private vocabulary | 84.55 | 48/48 | 24/48 |
| Same graph and padding, BF16 draft adapting between widths 4 and 16 | 74.01 | 48/48 | 24/48 |
| Same adaptive policy with W4A16 draft MLPs and private vocabulary | 83.57 | 48/48 | 24/48 |
| Fused residual target graph, BF16 draft | 81.29 | 21/48 | 15/48 |
| Fused residual target graph, W4A16 draft MLPs and private vocabulary | 85.65 | 21/48 | 15/48 |

The W4A16 profile packs every row of the draft MLPs and the private proposal vocabulary (1,377,304,576 weight elements in total). The target still verifies with its original vocabulary. With the BF16 draft and padding, adaptive proposals reduced draft positions per verification from 13.07 to 5.48 but also reduced delivered decode tokens per verification from 2.68 to 2.48. This policy remains opt-in. [FP8 graph traces and prompt-paired ratios](../replays/evidence/dflash-decode/qwen3-8b-fp8/report.json)

A bandwidth estimate explains why scheduling and draft-only changes cannot close the entire gap for a single block-7 draft at the current target precision. The GPU driver reports a 14,001 MHz peak memory clock, a 128-bit bus and 32 MiB L2. A dense target pass through the selected 4B BF16 matrices consumes 8.04 GB of weights. The 8B FP8 equivalent including scales uses 8.19 GB. Allowing all L2 to persist across rounds, peak DDR bandwidth, zero draft cost and eight committed tokens per round gives optimistic ceilings of 447 and 439 tok/s, respectively. The corresponding 5× official DSpark thresholds are 828 and 531 tok/s. This estimate assumes one verification round per weight scan, existing weight encodings and batch one. Longer verified spans or fewer stored bytes per weight change the bound. [4B device estimate](../replays/evidence/dspark-qwen3-4b/decode/weight-traffic.json) · [8B device estimate](../replays/evidence/dspark-qwen3-8b-fp8/decode/weight-traffic.json)


## Resident FP8 verification on Qwen3-8B

The packed FP8 target now captures the pinned kernel's activation quantization and matrix multiplication using fixed CUDA buffers. The target retains all original FP8 weights and scales. A fully populated block-7 learned draft still undergoes target verification. The CUDA graph is shared by requests to the resident instance, while each request owns its logical KV prefix.

| Panel | Fastest measured upstream DSpark | MuxRT eager with W4A16 draft | MuxRT graph with same draft | Graph / fastest upstream | Exact graph outputs vs fastest upstream |
| --- | ---: | ---: | ---: | ---: | ---: |
| 14 prompts × 3, cap 64 | 107.40 | 146.75 | 183.64 | 1.71× | 42/42 |
| 32 held-out prompts × 2, cap 256 | 60.33 | 82.35 | 97.04 | 1.61× | 64/64 |

These upstream controls used the original BF16 draft with both the published 0.3 confidence threshold and a full proposal block. The full-block upstream configuration was faster on both panels. On the held-out panel it matched the thresholded upstream reference on 46/64 trials. The MuxRT graph above used threshold 0.3. Its 64/64 agreement is specific to the fastest upstream control. The updated fivefold targets are 536.99 and 301.65 tok/s. [Short panel](../replays/evidence/dspark-qwen3-8b-fp8/decode/policies/short/report.json) · [Held-out panel](../replays/evidence/dspark-qwen3-8b-fp8/decode/policies/long/report.json)

With fixed-width verification, removing the confidence cutoff reached 183.70 tok/s on the short panel and 99.81 tok/s on the long panel. The long profile matched all 64 fastest-upstream outputs. Its BF16-draft graph control ran at 84.68 tok/s. Widening the target block to 16 positions and extending learned prefixes with history matched 36/64 outputs. That policy accepted 266 of 1,906 appended tokens, and ran at 96.87 tok/s. In the long-panel task checks, the fastest upstream control and each of these graph profiles passed all original MBPP assertions on 5/8 coding questions, answered 3/8 multiple-choice questions correctly and had 0/8 full-response exact matches in CMRC2018. Five multiple-choice responses lacked a parseable final choice. [Graph and policy counters](../replays/evidence/dspark-qwen3-8b-fp8/decode/policies/long/policies.json) · [MBPP execution](../replays/evidence/dspark-qwen3-8b-fp8/decode/policies/long/mbpp.json) · [Answer checks](../replays/evidence/dspark-qwen3-8b-fp8/decode/policies/long/answers.json)

The installed `Qwen3-8B-FP8-DSpark-Resident` package uses the full trained draft block, 64-column FP8 verification tiles, and a fixed 704-token graph capacity. Its two public profiles are `ar` and `dspark`. Both profiles returned the same multi-turn chat output with the compiler checkout absent from the worker. All original target and draft checkpoint shards share inodes with the local source checkpoints. The draft-only overlay retains every MLP and output vocabulary row.

| Installed profile, batch 1 | MuxRT decode tok/s | Fastest upstream DSpark | Ratio (paired 95% interval) | Exact vs fastest upstream |
| --- | ---: | ---: | ---: | ---: |
| 14 prompts × 3, cap 64 | 174.18 | 107.40 | 1.62× (1.58–1.67) | 42/42 |
| 32 mixed prompts × 2, cap 256 | 100.00 | 60.33 | 1.66× (1.64–1.67) | 64/64 |

The separate 320-capacity short experiment with the selected kernel and threshold reached 184.15 tok/s. The installed package short run restarted the service at capacity 704. These runs do not isolate graph capacity from process-to-process variation. The long benchmark's executable payload matches all 47 files of the installed package and its manifest configuration matches apart from the model name. Ordinary upstream generation agreed with the installed profile on 27/42 and 28/64 outputs. CrossWOZ used 67.7% of the long run's decode time and delivered 2.09 tokens per verification, compared with 5.54 for MMLU-Pro. [Package and chat receipts](../replays/evidence/dspark-qwen3-8b-fp8/decode/policies/release.json) · [Short trials](../replays/evidence/dspark-qwen3-8b-fp8/decode/policies/short/report.json) · [Long trials and per-source timings](../replays/evidence/dspark-qwen3-8b-fp8/decode/policies/long/report.json)

A separate qualification panel contains 64 unique source groups from eight domains. Its assignments and model-specific input IDs are frozen, and its groups are disjoint from the prior RSI timing panels listed in the protocol. The same source conversations have been rendered with the 4B and 0.8B checkpoint templates. They remain reserved for evaluating candidates after tuning. [Qualification protocol](../replays/evidence/qualification/qwen3-8b-fp8/protocol.json)

## Learned and history proposals

On the Qwen3-4B BF16 held-out panel, checking request-local suffixes before
the learned draft reduced graph throughput from 99.96 to 96.89 tok/s. The
two served profiles produced identical outputs in all 64 trials. The
prompt-paired 95% interval for their speed ratio was 0.953–0.982. Both
profiles and both upstream controls passed every original MBPP assertion on
seven of eight unique coding questions. The history-first policy is opt-in.
[4B paired measurements](../replays/evidence/dspark-qwen3-4b/decode/heldout/history/report.json) · [MBPP results](../replays/evidence/dspark-qwen3-4b/decode/heldout/history/mbpp.json)

## Qwen3.5-0.8B native MTP

The frozen panel contains eight GSM8K prompts and two each from MMLU-Pro, MBPP, CMRC2018 and CrossWOZ. Each arm generated 64 tokens three times for each prompt, with one request in flight. Decode timing starts at the first host-visible token and ends on delivery of the completed response. All arms used the same original BF16 target shard. The INT4 and INT8 profiles quantize only the private proposal head and retain every vocabulary row.

| Configuration | Decode tok/s | Exact outputs vs fastest upstream MTP |
| --- | ---: | ---: |
| SGLang 0.5.23 native MTP, width 2 | 316.80 | 48/48 |
| SGLang 0.5.23 native MTP, width 4 | 292.54 | 36/48 |
| SGLang 0.5.23 ordinary | 246.92 | 30/48 |
| MuxRT width 2, BF16 proposal | 277.18 | 30/48 |
| MuxRT width 2, INT8 proposal vocabulary | 308.83 | 30/48 |
| MuxRT width 4, INT8 proposal vocabulary | 312.67 | 33/48 |
| MuxRT width 2, INT4 proposal vocabulary | 329.67 | 36/48 |

The group-64 INT4 profile reached 1.041× the fastest of four upstream MTP configurations across SGLang 0.5.10 and 0.5.23. Its prompt-paired 95% throughput interval was 1.023–1.057. It matched ordinary SGLang 0.5.23 on 36/48 requests. Repeats share prompts and exact output equality is distinct from benchmark task accuracy. The fivefold threshold on this panel is 1,584 tok/s. [Paired results](../replays/evidence/mtp-decode/qwen35-08b/report.json) · [Configuration and checkpoint](../replays/evidence/mtp-decode/qwen35-08b/protocol.json) · [Frozen input IDs](../replays/evidence/mtp-decode/qwen35-08b/panel.jsonl.gz)

## Reproducible speed and tokens

| Target | Method and reference | Workload | Upstream tok/s | MuxRT tok/s | Exact full outputs |
| --- | --- | --- | ---: | ---: | ---: |
| Qwen3-4B, BF16 | DSpark vs DeepSpec | 14 prompts × 5, cap 64 | 150.30 | 155.99 | 70/70 |
| Qwen3-8B-FP8 | DSpark vs DeepSpec | 14 prompts × 5, cap 64 | 82.38 | 94.06 | 70/70 |
| Qwen3-8B-FP8 | DSpark vs DeepSpec | 32 different prompts × 2, cap 256 with EOS | 54.80 | 59.62 | 64/64 |
| Qwen3-4B, BF16 | First-generation DFlash vs z-lab Transformers | 14 prompts × 5, 64 tokens | 134.85 | 135.08 | 70/70 |
| Qwen3-4B, BF16 | First-generation DFlash vs z-lab Transformers | 16 mixed prompts × 5, 64 tokens | 80.20 | 80.39 | 80/80 |
| Qwen3-4B, BF16 | Prompt lookup vs Transformers 5.15.0 | 32 different prompts × 2, 256 tokens | 55.61 | 58.56 | 64/64 |
| SmolLM2-1.7B-Instruct, BF16 | Prompt lookup vs Transformers 5.15.0 | 32 different prompts × 2, 256 tokens | 112.31 | 120.50 | 64/64 |
| SmolLM2-135M-Instruct, BF16 | Prompt lookup vs Transformers 5.15.0 | 16 mixed prompts × 3, 64 tokens | 201.35 | 202.76 | 48/48 |
| Qwen3.5-0.8B, BF16 target | Native MTP with INT8 draft vocabulary vs SGLang 0.5.10 BF16 MTP | 8 GSM8K prompts × 16, 64 tokens | 266.52 | 290.12 | 128/128 |
| SmolLM2-1.7B with 135M BF16 draft | Independent assistant vs Transformers 5.24.1 | 16 mixed prompts × 3, 64 tokens | 79.38 | 106.34 | 48/48 |
| Same two SmolLM2 models | Independent assistant vs Transformers 5.5.4 | Same panel, separate environment | 82.15 | 105.48 | 48/48 |

On 8B DSpark the operator reuses one input conversion for multiple FP8 projections and caches static scales. Both engines emitted the same 8,996 tokens in the longer mixed test. Compared with the 64-token independent AR baseline on 14 prompts, MuxRT and upstream DSpark each matched 45/70 sequences. On 4B DSpark each matched 35/70 against AR. [DSpark 4B](../replays/evidence/dspark-qwen3-4b/README.md) · [DSpark 8B, both workloads](../replays/evidence/dspark-qwen3-8b-fp8/README.md)

The two leading DFlash configurations differ between workloads. The diverse 16-prompt author comparison required keeping the dense target's original projection matrices. A fused affine RMS pass retained the original reduction order. Sent through normal chat, the model can apply its own template and EOS, format the result and still use the speculative worker. The SmolLM2-135M lookup timing interval crosses equal speed. Its full token parity is repeatable on this panel.

The stand-alone SmolLM2 draft uses a package-owned CUDA graph. MuxRT owns the request, candidate transaction and rollback. In the 5.24.1 experiment graph replay raised assisted throughput from 74.16 to 106.34 tok/s. MuxRT ordinary decode reached 94.03 tok/s on the same requests and reproduced the assisted output in 33/48 cases. A separate normal chat request returned the same reply and EOS in both profiles.

## Mixed-panel limitations

With Qwen3.5-4B, SGLang native MTP reached 70.68 tok/s. MuxRT reached 70.87 with full BF16 and 76.26 with an INT8 proposal vocabulary. Both matched SGLang MTP on 9/16 complete outputs and 10/16 through the first stop. SGLang MTP itself matched its own ordinary target on 9/16 complete outputs. On a separate 8-prompt mixed panel the faster 0.8B MTP configuration matched SGLang on 4/8 prompts. A speed win on GSM8K does not establish full mixed-domain sequence parity.

For Qwen3-4B EAGLE3 with three proposals, MuxRT's full-BF16 and W8A8-draft profiles measured 57.73 and 60.69 tok/s, respectively. An isolated repeat of SGLang 0.5.10 measured 59.45. The target stayed BF16. Both MuxRT profiles produced identical outputs across 88 requests, but only 10/16 distinct mixed prompts matched SGLang through the full 64-token budget.

DFlash serving with SGLang 0.5.23 is a separate baseline from the authors' Transformers loop. On Qwen3-4B, the fastest measured MuxRT serving variant reached 85.54 vs 91.56 tok/s and reproduced 11/16 complete outputs. On Qwen3.5-4B, the MuxRT hybrid graph and packed target/draft projections reached 81.90 vs 86.59 tok/s, matching 10/16 complete reference outputs. The release required six recurrent-state slots and a 2,048-token pool for this one-request deployment. Each reference request reported zero cached input tokens.

The companion AxonMill checkout stores the full matrix in `evidence/speculative-matrix.md` and the corresponding per-request measurements under `evidence/{mtp,eagle3,dflash,lookup,assisted}`. The frozen panels include knowledge, code, Chinese reading comprehension and multi-turn dialogue. The answer-level diagnostic covers multiple-choice and extractive QA only. Strict token equality, answer correctness and speed are reported separately. EAGLE-4, DFlash 2, JetSpec++ and batched sampling have separate acceptance requirements. [Runtime contracts and upstream protocols](speculative-decoding-references.md)
