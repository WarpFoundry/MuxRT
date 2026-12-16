# Dense BF16 streaming against SGLang

One RTX 5060 Ti 16 GB. Native worker and default descriptors from
1956f8c2 with the optional CUTLASS and FlashInfer headers and pair
placement. No measured view hints. SGLang 1.0.0 used
`sglang.srt.entrypoints.engine.Engine.async_generate` with
`FlashInferAttnBackend`, PyTorch 2.14.0+cu130 and FlashInfer 0.7.4.
The scheduler reported BF16 model, output head and KV, 16-token pages,
4096 tokens of capacity and reduced BF16 matmul reduction disabled.
The reference retained CUDA graph capture. Both clients sent the same
token IDs from the respective stock checkpoints and chat descriptors.
There was no pruning, quantization, speculative decoding or prefix reuse.

The shared client alternates isolated one-token requests with streams of
64 tokens using greedy sampling and ignoring EOS. Each service handles
one warm-up burst followed by eight groups of four questions. Grading
stops at EOS. Report input tokens per client second until all isolated
replies arrive. Stream decode counts tokens delivered after all requests
have produced their first token. Sample GPU process-group memory every
20 ms including initialization. Short-lived peaks can be missed.
Budgets are 4096 MiB for Qwen3-0.6B and 6144 MiB for SmolLM2-1.7B-Instruct.
The native planner enforces its cap. The reference uses a fixed KV
capacity and its sampled consumption must also fit.

## Results

Each pair is MuxRT / SGLang. Percentage gains use SGLang as the
denominator. These are different native layouts and budgets from
[the constrained vLLM experiment](../service-widths/README.md).
Do not rank the two reference engines across these experiments.

| Checkpoint | First engine | Input tok/s | Gain % | Decode tok/s | Gain % | Peak MiB | Correct / 32 |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | SGLang | 28944.84 / 16664.65 | 73.69 | 1243.95 / 1080.02 | 15.18 | 2542 / 2884 | 17 / 17 |
| Qwen3-0.6B | MuxRT | 29224.41 / 14614.53 | 99.97 | 1220.73 / 1080.06 | 13.02 | 2542 / 2864 | 17 / 17 |
| SmolLM2-1.7B-Instruct | SGLang | 11866.02 / 8786.48 | 35.05 | 486.48 / 449.36 | 8.26 | 5902 / 5328 | 21 / 21 |
| SmolLM2-1.7B-Instruct | MuxRT | 11734.10 / 8859.79 | 32.44 | 485.66 / 449.33 | 8.09 | 5902 / 5328 | 21 / 21 |

Neither model meets the complete target across both launch orders.
Qwen3 selected row-cache-28. Its decode gain had paired 95% intervals
of 13.83–16.25% and 11.34–15.03%. All visible token IDs matched.
SmolLM2 selected row-cache-15. It used an additional 574 MiB and its
decode gain fell short of 15%. Before EOS, add/1 differed in both
orders and sort/6 in the first. The same exact answers passed on both
engines. This small panel does not establish general quality equivalence.

## Native storage diagnostic

After both orders, two extra native starts used a separate installed
descriptor setting `bf16_single_copy` and `bf16_prefill_cache` to true
without a probe length. Same budgets, service configuration, inputs and
native worker binary. See single and single2 in each directory. All
2048 streamed token IDs per run and the isolated first tokens matched
the corresponding default native run.

| Model | Layout | Input tok/s | Decode tok/s | Peak MiB |
|---|---|---:|---:|---:|
| Qwen3-0.6B | prefill-attention-28 | 24516.06, 24302.84 | 1277.09, 1252.64 | 2062 |
| SmolLM2-1.7B-Instruct | prefill-attention-24 | 9429.65, 9423.13 | 526.37, 526.77 | 4558 |

For SmolLM2 the smaller layout saved 1344 MiB and increased decode
throughput at a cost of roughly 20% in input throughput. These additional
runs did not alternate with the reference and do not change the gate.
Using all available memory on the resident row cache can therefore
hurt a decode-heavy workload.

## Replay

Use [the protocol](../../../../../../docs/native-comparison.md#dense-bf16-streaming-comparison)
and the model-specific stock profile from extensions/dense-cuda. Run the
following from the repository root in an environment with SGLang and
its CUDA build dependencies. The native executable uses the same CUDA
installation. The first SGLang run may compile FlashInfer kernels. This
host needed the CUDA 13 runtime available to the linker as libcudart.so.

```bash
T=replays/benchmarks/native_stock
MODEL="$HOME/models/Qwen3-0.6B"
PROFILE=qk-norm
BUDGET=4096
# For SmolLM2-1.7B-Instruct use PROFILE=plain and BUDGET=6144.
export MUXRT_CPU_PLACEMENT=pair
opts=(--isolate-first --budget-mib "$BUDGET" --width 4 --seed 93624173
      --sequence-profile "extensions/dense-cuda/$PROFILE/plugin.json")
mkdir -p "$OUT"
for name in bf16-sglang bf16-muxrt bf16-reverse-muxrt bf16-reverse-sglang
do
  engine=(--sglang)
  if [[ "$name" == *muxrt ]]; then engine=(--binary "$APP/bin/muxrt"); fi
  python "$T/client_burst.py" "$MODEL" "$OUT/$name.json" "${opts[@]}" "${engine[@]}"
done
python "$T/check_client_burst.py" "$OUT" "$MODEL" bf16 --sglang --engine-target "${opts[@]}"
```

Set APP to the native installation and OUT to a new directory. To
recheck the committed data, use just the checker with OUT pointing at
the corresponding checkpoint subdirectory. Both checks should return 1.
