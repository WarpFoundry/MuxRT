# Speculative decoding qualification

All measurements in this report use one RTX 5060 Ti with 16 GiB, one request in flight and greedy decoding. A timed MuxRT request goes through the service socket, scheduler and resident model worker. Each upstream implementation runs independently with the same local checkpoints and rendered prompt IDs. Rates include prefill and output delivery. A result applies to the stated checkpoint, proposal policy, precision, implementation and workload. A paper's results on different hardware and concurrency require a separate comparison.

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

On 8B DSpark the operator reuses one input conversion for multiple FP8 projections and caches static scales. Both engines emitted the same 8,996 tokens in the longer mixed test. Compared with the 64-token independent AR baseline on 14 prompts, MuxRT and upstream DSpark each matched 45/70 sequences. On 4B DSpark each matched 35/70 against AR. [DSpark 4B](../tests/evidence/dspark-qwen3-4b/README.md) · [DSpark 8B, both workloads](../tests/evidence/dspark-qwen3-8b-fp8/README.md)

The two leading DFlash configurations differ between workloads. The diverse 16-prompt author comparison required keeping the dense target's original projection matrices. A fused affine RMS pass retained the original reduction order. Sent through normal chat, the model can apply its own template and EOS, format the result and still use the speculative worker. The SmolLM2-135M lookup timing interval crosses equal speed. Its full token parity is repeatable on this panel.

The stand-alone SmolLM2 draft uses a package-owned CUDA graph. MuxRT owns the request, candidate transaction and rollback. In the 5.24.1 experiment graph replay raised assisted throughput from 74.16 to 106.34 tok/s. MuxRT ordinary decode reached 94.03 tok/s on the same requests and reproduced the assisted output in 33/48 cases. A separate normal chat request returned the same reply and EOS in both profiles.

## Mixed-panel limitations

With Qwen3.5-4B, SGLang native MTP reached 70.68 tok/s. MuxRT reached 70.87 with full BF16 and 76.26 with an INT8 proposal vocabulary. Both matched SGLang MTP on 9/16 complete outputs and 10/16 through the first stop. SGLang MTP itself matched its own ordinary target on 9/16 complete outputs. On a separate 8-prompt mixed panel the faster 0.8B MTP configuration matched SGLang on 4/8 prompts. A speed win on GSM8K does not establish full mixed-domain sequence parity.

For Qwen3-4B EAGLE3 with three proposals, MuxRT's full-BF16 and W8A8-draft profiles measured 57.73 and 60.69 tok/s, respectively. An isolated repeat of SGLang 0.5.10 measured 59.45. The target stayed BF16. Both MuxRT profiles produced identical outputs across 88 requests, but only 10/16 distinct mixed prompts matched SGLang through the full 64-token budget.

DFlash serving with SGLang 0.5.23 is a separate baseline from the authors' Transformers loop. On Qwen3-4B, the fastest measured MuxRT serving variant reached 85.54 vs 91.56 tok/s and reproduced 11/16 complete outputs. On Qwen3.5-4B, the MuxRT hybrid graph and packed target/draft projections reached 81.90 vs 86.59 tok/s, matching 10/16 complete reference outputs. The release required six recurrent-state slots and a 2,048-token pool for this one-request deployment. Each reference request reported zero cached input tokens.

The companion AxonMill checkout stores the full matrix in `evidence/speculative-matrix.md` and the corresponding per-request measurements under `evidence/{mtp,eagle3,dflash,lookup,assisted}`. The frozen panels include knowledge, code, Chinese reading comprehension and multi-turn dialogue. The answer-level diagnostic covers multiple-choice and extractive QA only. Strict token equality, answer correctness and speed are reported separately. EAGLE-4, DFlash 2, JetSpec++ and batched sampling have separate acceptance requirements. [Runtime contracts and upstream protocols](speculative-decoding-references.md)
