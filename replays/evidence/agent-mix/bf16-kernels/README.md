# BF16 kernel attribution on RTX 5060 Ti

These traces compare the installed MuxRT speech-window-preview dense worker
(gate-cache-36) with vLLM 0.35.0 on Qwen3-4B. Both used the same checkpoint,
full BF16 reductions, BF16 KV, greedy decoding, no pruning, no speculation,
no prefix reuse and four available sessions. The replay repeats or truncates
the first four panel inputs to a common length. This creates synthetic
workloads without answer labels.

Each cell below is the sum of CUDA kernel durations in milliseconds.
First includes processing the prompt and choosing the first token.
Step estimates one additional decode iteration for the entire batch.
After warming with 17 outputs we requested 1, 17, 17, 1 outputs per row.
We subtracted the average one-output sum from the average 17-output sum
and divided by 16. CPU work, gaps and copies are excluded. Overlapping
kernels count separately. CUPTI can perturb execution. Use the
[streaming comparison](../four/client/stream/opening/README.md) for
untraced client delivery on labeled inputs.

| Rows | Input per row | First MuxRT | First vLLM | Step MuxRT | Step vLLM | Different token IDs / compared |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 25.873 | 26.663 | 18.004 | 20.530 | 0 / 36 |
| 1 | 512 | 79.204 | 82.627 | 18.095 | 20.735 | 0 / 36 |
| 4 | 128 | 86.135 | 84.166 | 19.723 | 21.232 | 8 / 144 |
| 4 | 512 | 314.912 | 327.135 | 20.460 | 21.603 | 0 / 144 |

At four rows of 512 tokens, the same CUTLASS BF16 64x64 GEMM symbol
accounts for 288.226 ms in MuxRT and 294.253 ms in vLLM during first
token generation. MuxRT's 2560 by 19456 cached gate/up product accounts
for 7.076 ms per additional iteration. The matrix implementation and
weight access here merit separate controlled experiments. Kernel names
and durations alone do not measure memory traffic or tensor core utilization.

At four rows of 128 tokens MuxRT lost on first-token kernel time.
The two vLLM first-token runs have 836 and 418 kernels respectively,
versus 660 in both MuxRT runs. Differences in scheduling may affect the
subtraction estimate. In the two longer replies all eight cross-engine
differences occurred in the second row. MuxRT repeated its sequence,
while vLLM changed three positions between runs. The first tokens agreed.
The cause and impact on labeled tasks are unresolved. These two samples
per length cannot establish a stable performance or accuracy advantage.

## Reproduce

Run from the repository root in the [client environment](../four/client/README.md).
Set BF to the Qwen3-4B directory, CLI to the installed executable, LIB to
the CUDA 13 package root containing include/cupti.h and lib/libcupti.so.13,
and CUDA_HOME to the toolkit root. Use a fresh private output directory.

```sh
T=replays/benchmarks/native_stock
out=$(mktemp -d)
export LD_LIBRARY_PATH="$LIB/lib:$LD_LIBRARY_PATH"
g++ -O2 -shared -fPIC "$T/kernel_trace.cpp" -I"$LIB/include" -I"$CUDA_HOME/include" \
    -L"$LIB/lib" -l:libcupti.so.13 -o "$out/trace.so"
python "$T/kernel_trace.py" "$BF" "$out/mux" "$out/trace.so" --binary "$CLI"
python "$T/kernel_trace.py" "$BF" "$out/vllm" "$out/trace.so"
python "$T/check_kernel_trace.py" "$out" --compact
python "$T/check_kernel_trace.py" replays/evidence/agent-mix/bf16-kernels
```

The injection library uses CLOCK_MONOTONIC for CUPTI and the client.
Each archived kernel lists start offset from request submission (ns),
duration (ns), name index, grid X and block X. The archives include warmups
and exclude setup and a trailing flush workload. The checker reports
differences without treating synthetic outputs as an accuracy gate.
