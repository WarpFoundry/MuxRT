# RTX 5060 Ti phase measurements

The [hardware probe](device.txt) describes this 16 GiB card. The 32 MiB
L2 is much smaller than the Qwen3-4B W8 weights. Decode streams aligned
weight rows and fuses the single-row KV append with attention. Prefill
reuses rows across 32 tokens per block, staging compressed codes in
shared memory and expanding register operands for BF16 Tensor Cores.
The 18 KiB buffers allow at most five such blocks per SM by shared memory
alone. Actual residency also depends on register use and other limits.
These measurements cover only this GPU and checkpoint.

The [shared artifact and label definitions](../channel/README.md) apply.
The rc18 Linux tarball SHA-256 is
`44af2e6d82fac8370c467649e9724559db18dd306888a45fe6a86b602ddcd665`.
Each engine gets two 1,024-token slots, one active request, no prefix
reuse and the same 16 greedy prompts. Both vLLM processes reported 2,048
GPU KV tokens at 288 MiB. Each fresh process warms up once. The first
vLLM series preceded rc17 and rc18. The second followed both rc18 series.
Each series has three passes except the two-pass rc17 comparison.

First-token time includes admission, prompt processing and the first
sample. Prompt throughput divides all input tokens by summed first-token
time. Decode divides 16 × 63 tokens by summed intervals from first to
last token. MuxRT measures accepted requests through trace step completion.
vLLM measures from before add_request through returned engine step events.
The common wall timer includes JSON transport for all 64 tokens. Internal
precision differs too, with FP32 KV and corrected BF16 prefill in MuxRT
and BF16 in vLLM. Treat phase differences as diagnostic. The checker
keeps both comparability gates closed for these archives.

## Results

Medians across passes are shown below. The full range for decode was
85.51–85.92 tokens/s on rc18 and 84.96–85.00 on vLLM. The small measured
gap needs confirmation with identical event boundaries.

| Engine | First token ms | Prompt tokens/s | Decode tokens/s | Wall output tokens/s |
| --- | ---: | ---: | ---: | ---: |
| rc17 | 96.09 | 1488.84 | 81.00 | 73.18 |
| rc18 | 67.48 | 2120.02 | 85.78 | 79.74 |
| vLLM 0.35.0 | 34.52 | 4144.83 | 84.99 | 82.46 |

The six-subject MMLU-Pro panel scores only the first token. With the
answer prefix, rc18 and native BF16 scored 168/384 and vLLM scored
167/384. Without it, rc18 scored 135/384 against 136/384 on both
references. In the only plain case where vLLM answered correctly
and rc18 missed (business, ID 220), rc18 began with token 1249
(`To`) and vLLM returned `A`. The plain runs had 123 invalid first
tokens on rc18 and 121 on vLLM. These results include instruction
following and cannot establish accuracy on complete answers.

## Replay

Prepare panel.json and prefix.json following the shared artifact instructions.
Set BIN17 and BIN18 to the respective release executables. Run sequentially.

```bash
T=replays/benchmarks/native_stock
nvcc "$T/phase_device.cu" -o phase_device
./phase_device > device.txt
python3 "$T/phase_bench.py" vllm "$VLLM" "$W8" vllm.json
python3 "$T/phase_bench.py" native "$BIN17" "$W8" rc17.json --repeats 2
python3 "$T/phase_bench.py" native "$BIN18" "$W8" rc18.json
python3 "$T/channel_bench.py" native "$BIN18" "$W8" prefix.json quality.json --repeats 1
python3 "$T/phase_bench.py" native "$BIN18" "$W8" rc18-b.json
python3 "$T/phase_bench.py" vllm "$VLLM" "$W8" vllm-b.json
python3 "$T/channel_bench.py" native "$BIN18" "$W8" panel.json plain.json --repeats 1
gzip -n {vllm,rc17,rc18,quality,rc18-b,vllm-b,plain}.json
```

Audit the [summary](summary.json) from the repository root with
`python3 replays/benchmarks/native_stock/check_phases.py replays/evidence/agent-mix/tiles`.
The checker requires exact continuations against each engine's own
frozen outputs. It verifies both sets of 384 MuxRT predictions against
rescored rc16 answers. A changed prediction requires a fresh quality audit.
