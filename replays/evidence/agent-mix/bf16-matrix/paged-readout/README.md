# Batched vocabulary projection on paged BF16

The `6698d478` CUDA worker batches raw vocabulary projection and can use
expired projection scratch for the complete set of scores. A three-row
ordinary BF16 projection reads each weight once. The previous worker was
`ec033634`. Both used four sessions, 1024 context, BF16 weights and pages,
FP32 accumulation, no pruning or speculation, 5328 MiB per service, seed
20261229 and one RTX 5060 Ti. The panel has eight bursts of four prompts.
Each 64-token stream is paired with a separate first-token request.

## Native controls

The table gives pooled percent gains across old / new / new / old runs.
The native controls use the stock FP32 vocabulary scores. All 32 sequences
matched across all four starts of each workload.

| Checkpoint | Prefill | Decode | End to end | Sampled peak MiB, both |
|---|---:|---:|---:|---:|
| SmolLM2-135M-Instruct, raw | 6.19 | 28.53 | 27.32 | 612 |
| Huihui-MoE-1B-A0.6B-SFT, already batched | 0.46 | 0.09 | 0.06 | 2884 |

## Independent services

These runs used the [imported descriptor](descriptor.json) with BF16
vocabulary rounding on the same new worker for SmolLM2-135M-Instruct.
Each pair shows reference-first / native-first gains in percent. SGLang
verified that input and output weights matched in device memory. The
native outputs matched across both orders and both comparisons.

| Reference | Prefill | Decode | End to end | Peak MiB, native / reference |
|---|---:|---:|---:|---:|
| vLLM 0.35.0 | 112.09 / 115.76 | 0.48 / 0.75 | 5.16 / 6.51 | 612 / 688 |
| SGLang 1.0.0 | 54.35 / 44.51 | −5.96 / −5.76 | −2.32 / −2.47 | 612 / 1372 |

All four comparisons miss the +15% decode requirement. The paired vLLM
decode intervals cross zero. All three engines answered just one of the
32 tasks correctly. No reference answer was lost, but this panel provides
very little evidence about general quality.

Run from the repository root on the measurement GPU with the original
MoE file (implicit tied head). The verifier returns nonzero for the
external misses and skips no order.

```sh
export PYTHONPATH="$PWD/replays/benchmarks/native_stock:$PWD:${PYTHONPATH:-}"
python replays/evidence/agent-mix/bf16-matrix/paged-readout/verify.py "$SMALL" "$MOE"
```
