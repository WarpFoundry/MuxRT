# BF16 one-output bursts and streamed decode

MuxRT d249600c with CUTLASS and vLLM 0.35.0 ran on one RTX 5060 Ti.
Each used the same unmodified BF16 checkpoint and tokenizer per model,
full reductions, BF16 KV, four 1024-token slots, page size 16, greedy
sampling, no prefix reuse, pruning, quantization or speculation. The
four-request bursts contain copy, counting, sorting and addition tasks.
Each process warmed up with the first burst, then ran eight measured
bursts. Process order was vLLM, MuxRT, MuxRT, vLLM.

One request per prompt stops after a single output. Input throughput
divides the prompt token count by the sum of those burst times up to
the last delivery. It includes scheduling, prefill, selection and
delivery. Another request for that same prompt streams 64 tokens.
The order of these two bursts alternates. The checker requires the
same first token on both requests within each engine. Decode counts
tokens received after the last first delivery on the long stream,
over its remaining time. Full-stream throughput uses all 64 outputs
and the entire stream time. These are client measurements.

| Model and order | Input M/V tok/s | Decode M/V tok/s | Correct M/V | Different before EOS |
|---|---:|---:|---:|---:|
| Qwen3-0.6B forward | 30162 / 17772 | 1139 / 1050 | 17 / 17 | 0 |
| Qwen3-0.6B reverse | 27302 / 12262 | 1141 / 1049 | 17 / 17 | 0 |
| SmolLM2-1.7B forward | 9317 / 9153 | 510 / 437 | 21 / 21 | 1 |
| SmolLM2-1.7B reverse | 9231 / 9197 | 516 / 438 | 21 / 21 | 1 |

Both engines answered the same subset correctly. SmolLM2 differed on
add/1, which both missed. The 95% paired bootstrap intervals for
SmolLM2 input throughput changes span zero in both orders
(-0.92 to +5.26% and -2.74 to +4.84%). Qwen3 input throughput varies
substantially across runs. These 32 tasks do not establish general
accuracy or sustained phase gains.

The 10000 MiB ceiling limits native planning. Both process groups were
sampled every 20 ms. The row caches consume additional memory. Measured
peaks were 2542 vs 2022 MiB for Qwen3 and 6766 vs 4552 MiB for SmolLM2.
Sampling can miss transients. vLLM had no driver-enforced limit.

## Replay

Use the [shared client environment](../../four/refresh/shared-client/README.md).
Set Q06 and SM to the local checkpoint directories. To collect new runs
use a fresh directory in place of E, run client_burst.py with the same
model and options and pass --binary only for MuxRT. Name the files
bf16-vllm.json, bf16-muxrt.json, bf16-reverse-muxrt.json and
bf16-reverse-vllm.json respectively.

```bash
T=replays/benchmarks/native_stock
E=replays/evidence/agent-mix/bf16-matrix/isolated
for model in "$Q06" "$SM"; do
    plugin=qk-norm
    if [ "$model" = "$SM" ]; then plugin=plain; fi
    python "$T/check_client_burst.py" "$E/$(basename "$model")" "$model" bf16 \
        --sequence-profile "extensions/dense-cuda/$plugin/plugin.json" \
        --seed 93624173 --isolate-first --width 4 --budget-mib 10000
done
```
