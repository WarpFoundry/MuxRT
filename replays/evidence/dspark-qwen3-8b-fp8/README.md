# DSpark on the 8B FP8 target

The optional MuxRT package served **94.06 output tokens/s** on an RTX 5060 Ti. The original DeepSpec evaluator served **82.38** with the same target checkpoint and draft. MuxRT gained **14.18%** over the reference and matched every generated token in all 70 requests. The median paired panel speedup was **10.59%**. The one-sided 95% lower bound on the median ratio was **1.0982**. [Operator results](shared-input.json) · [MuxRT traces](shared-input.jsonl.gz)

| Arm | Output tokens/s | Exact sequences vs official DSpark | Exact sequences vs AR |
| --- | ---: | ---: | ---: |
| Independent Transformers AR | 25.08 | 45/70 | 70/70 |
| Original DeepSpec DSpark evaluator | 82.38 | 70/70 | 45/70 |
| MuxRT with the 4B target-affine and cached Markov configuration | 79.83 | 70/70 | 45/70 |
| MuxRT with shared FP8 inputs and cached weight scales added | **94.06** | **70/70** | **45/70** |

The 4B configuration alone was 3.10% slower than the 8B upstream evaluator. The additional operator shares each dynamic FP8 input across the query, key and value projections, and across the MLP gate and up projections. It converts each immutable weight scale to FP32 once when loading the package. The individual matrix shapes, FP8 weights, vendor activation quantization and vendor matmuls stay the same. On a two-layer FP8 Qwen3 fixture the resulting logits matched the original path bitwise at input widths 1, 7, 8, 33 and 64. [Initial 8B results](report.json)

Independent AR and both DSpark implementations differed on five of the 14 distinct prompts. The five prompts were GSM8K/1, GSM8K/5, MBPP/0, MBPP/1 and MT-Bench/0. The panel measures deterministic generation fidelity at a 64-token cap. Downstream answer quality requires separate task scoring. All four paths completed all five panel repeats at batch one. Latency includes prompt prefill and, for MuxRT, service dispatch. [AR traces](ar.jsonl.gz) · [Official traces](official.jsonl.gz)

Two warmup requests preceded each timed arm. The first timed panel ran at 52.66 tokens/s for the official implementation and 64.90 for the selected package. Pooling the following four repeats gives 95.92 and 105.96 tokens/s, respectively, a 10.47% gain. All five repeats are included in the reported 94.06 and 82.38.

The target is Qwen's official 8B FP8 checkpoint and the trained draft is DeepSeek's BF16 block-7 checkpoint. The DeepSpec paper used a BF16 target. These measurements use Transformers' native fine-grained FP8 Triton implementation on SM120. The same fourteen raw prompts were rendered with the 8B tokenizer and chat template. The resulting token identifiers also matched the earlier Qwen3-4B panel byte for byte. [Setup and pinned revisions](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/dspark/README.md) · [4B results](../dspark-qwen3-4b/README.md)

Stage the selected package on the filesystem containing both downloaded checkpoints. Set `AXON_RUNTIME` to AxonMill's `axonmill/runtime` directory.

```bash
python replays/benchmarks/dspark/benchmark.py stage \
  --target "$TARGET" --draft "$DRAFT" --output "$PACKAGE" --model dspark-qwen3-8b-fp8-shared \
  --grant-mib 15360 --context 320 --fp8-kernel-revision 11ecd2182a4efedc61eaf8f91f599e62e77791e1 \
  --norm "$AXON_RUNTIME/norm.py" --norm-mode affine --selector "$AXON_RUNTIME/dspark_markov.py" \
  --fp8-shared-input "$AXON_RUNTIME/fp8_shared_input.py"
```

## Independent 32-prompt run with natural stops

A separate workload used eight prompts per source from MMLU-Pro, MBPP, CMRC2018 and CrossWOZ, two measured passes, batch one, greedy decoding, native EOS and at most 256 generated tokens. The FP8 target and BF16 block-7 draft are the same as above. The 8B tokenizer rendered the prompt histories independently. The package used a 704-token context with a 15,360 MiB device grant. Four prompts were warmed before each measured arm. Both arms emitted 8,996 tokens in 64 requests.

| Upstream DSpark | MuxRT DSpark | MuxRT / upstream | Complete output agreement |
| ---: | ---: | ---: | ---: |
| 54.80 tok/s | 59.62 tok/s | 1.088× | 32/32 distinct, 64/64 requests |

The paired 95% bootstrap interval across whole prompt IDs is 1.079–1.094. Prompt lengths and early stops affect throughput. Compare rates within the same workload. [Raw service and upstream transcripts and statistics](long/comparison.json)
