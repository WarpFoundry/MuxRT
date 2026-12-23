# Direct token delivery on four concurrent requests

The [same client](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/client_burst.py)
used for the [final-only comparison](../README.md) now measures every
token of the full 64-token response. Both services use one JSON line
per delivered token. The final line carries the complete sequence and
the client verifies every preceding index and token against that reply.
The vLLM adapter uses AsyncLLM with DELTA and verifies one token per
packet. MuxRT uses the installed generation plugin with `input.stream`.
The adapter, local pipes, JSON processing and client scheduling are part
of the service measurement. These numbers do not isolate CUDA time.

All four requests are written together. Each arrival is timestamped
immediately after the client reads a line, before parsing it. Prefill
throughput counts prompt tokens from submission until the last request
receives its first token. Decode throughput counts only tokens delivered
after that point, ending at the last response. Early tokens are included
in delivered throughput, which counts all 4096 generated tokens per run.
Time to first token (TTFT) is measured individually from the same batch
submission. P95 uses nearest rank across 64 requests.

This uses the RTX 5060 Ti, driver 595.112.07, Qwen3-4B, MuxRT
stream-preview and vLLM 0.35.0. Within each precision both processes
hash the same model and tokenizer files. Both use BF16 KV with 16-token
pages, 1024 tokens per slot, four slots, greedy sampling, no pruning,
no speculation and no prefix reuse. BF16 uses full reductions. NVFP4
uses compressed-tensors weights. MuxRT uses the default capacity policy.
Each service warms one group before the same 16 measured groups. Reversing
the service order repeats those 64 prompts. The panel is not a held-out
test of model generalization.

## Reproduce

Follow the [environment setup](../README.md#reproduction) using the
new stream-enabled package for CLI. Use a fresh output directory.

```sh
out=$(mktemp -d)
for mode in bf16 nvfp4; do
    model=$BF
    if [ "$mode" = nvfp4 ]; then model=$FP; fi
    python "$T/client_burst.py" "$model" "$out/$mode-muxrt.json" --binary "$CLI" --stream
    python "$T/client_burst.py" "$model" "$out/$mode-vllm.json" --stream
    python "$T/client_burst.py" "$model" "$out/$mode-reverse-vllm.json" --stream
    python "$T/client_burst.py" "$model" "$out/$mode-reverse-muxrt.json" --binary "$CLI" --stream
    python "$T/check_client_burst.py" "$out" "$model" "$mode" --stream
done
```

The [checker](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/check_client_burst.py)
can read the compressed runs in this directory. It checks both phase
rates and per-item retention in each order. The paired 95% intervals
resample whole groups, including the number of tokens delivered after
the common decode boundary. They quantify variation within the panel.

## Results

The three throughput columns are tokens/s. Scores are exact answers
out of 64. Early is the number of decode tokens delivered before the
last request received its first token.

| Precision | First service | Service | Prefill | Decode | Delivered | TTFT mean / P95 ms | Early | Score |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | MuxRT | MuxRT | 6131.43 | 194.01 | 166.73 | 236.47 / 282.19 | 0 | 56 |
| BF16 | MuxRT | vLLM | 5783.79 | 187.19 | 160.58 | 231.19 / 307.08 | 8 | 54 |
| BF16 | vLLM | MuxRT | 6100.58 | 193.68 | 166.37 | 237.65 / 283.44 | 0 | 56 |
| BF16 | vLLM | vLLM | 5658.63 | 186.64 | 160.02 | 208.50 / 310.88 | 20 | 54 |
| NVFP4 | MuxRT | MuxRT | 24932.66 | 483.35 | 441.74 | 58.13 / 70.01 | 0 | 31 |
| NVFP4 | MuxRT | vLLM | 21274.68 | 464.86 | 421.17 | 58.84 / 83.81 | 18 | 31 |
| NVFP4 | vLLM | MuxRT | 25089.70 | 487.44 | 445.39 | 57.78 / 69.91 | 0 | 31 |
| NVFP4 | vLLM | vLLM | 22016.01 | 465.09 | 422.58 | 57.92 / 76.13 | 14 | 31 |

Both orders retained all vLLM successes. MuxRT also solved lookup/3
and sort/2 in BF16. Its 16,384 output IDs matched the corresponding
final-only runs exactly. vLLM differed from its final-only runs on
2 and 3 sequences in BF16 and 8 and 4 in NVFP4, respectively. This
does not identify a cause or resolve earlier asynchronous losses.

BF16 prefill and decode throughput increased by 6.01–7.81% and
3.64–3.78% respectively. Mean TTFT was worse in both orders even
though P95 was lower. MuxRT delivered the first tokens together
while vLLM sometimes delivered earlier rows independently. This is
a reason to examine prompt batching and the timing of row publication.
NVFP4 throughput rose 13.96–17.19% and 3.98–4.81% respectively.
The two NVFP4 services still scored substantially below BF16.
