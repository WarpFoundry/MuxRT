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

## Four interleaved inputs

The next worker, `442ef7fd`, stores four normalized rows by channel for
unpacked BF16 matrices. The old worker in each native crossover is
`6698d478`. Every sequence matched across the four starts of each panel.
The [second seed](quad/20261231) exercises another set of inputs.
The external order pairs repeat seed 20261229 with the same optional
BF16 scores and 5328 MiB budget. The verifier compares the actual native
outputs of both BF16 builds across all eight external orders.

| Comparison | Prefill % | Decode % | End to end % |
|---|---:|---:|---:|
| Native, 20261229 | −0.23 | 6.70 | 6.30 |
| Native, 20261231 | 1.35 | 8.02 | 7.51 |
| vLLM 0.35.0 | 119.56 / 148.31 | 8.16 / 9.51 | 14.76 / 16.08 |
| SGLang 1.0.0 | 77.07 / 67.84 | 1.15 / 1.77 | 5.98 / 6.02 |

The sampled peaks and answer counts were unchanged. All four new
external comparisons still missed the decode threshold. The first
SGLang decode interval includes zero. The observed improvement applies
to the tested raw layout. The full-window and packed input kernels
retain their own access patterns.

## Independent KV append

The [append comparison](append/README.md) adds the device experiment,
the unrestricted candidate, the SM-limited worker, and fresh vLLM and
SGLang orders. The command above verifies these records too.
