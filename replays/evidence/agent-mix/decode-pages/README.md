# Decode graph changes on RTX 5060 Ti

The [rc37 setup](../long-prefill/README.md) provides the frozen baseline.
All candidate runs use the same rc37 host with a locally rebuilt worker.
The checker pins the worker hashes. The fused worker (fddf6dc4) combines
residual addition with the following input RMS normalization at 35 layer
boundaries per decode step. The split experiment adds shared page indices
for K/V and a 32 KiB XOR layout for each attention tile.

Each precision uses the same unpruned checkpoint, BF16 KV and greedy
decoding without speculative decoding on both engines. The vLLM 0.35.0
FlashInfer runs and rc37 results are archived controls. Each native
candidate ran three new passes over eight pairs per panel, 64 tokens
per request. These panels check continuations and throughput. No new
task accuracy evaluation was performed for these worker builds.

## Median throughput in tokens/s

All timed continuations match the reference. The first four numeric
columns show decode. The last two show prefill.

| Precision | Panel | vLLM | rc37 | Fused | Fused + split | vLLM prefill | Fused + split prefill |
|---|---|---:|---:|---:|---:|---:|---:|
| BF16 | Chat | 96.37 | 96.50 | 96.65 | 96.63 | 5428.70 | 5503.66 |
| BF16 | Mixed lengths | 95.23 | 95.60 | 95.60 | 95.67 | 5863.60 | 6009.47 |
| NVFP4 | Chat | 229.38 | 236.81 | 237.83 | 237.61 | 15025.55 | 19022.53 |
| NVFP4 | Mixed lengths | 223.03 | 230.63 | 231.60 | 233.22 | 21197.18 | 22929.64 |

The split change reduced isolated attention time in all seven cases.
For two 960-token sequences the median fell from 0.7012 to 0.6368 ms.
Both mixed-length decode medians improved over fusion alone, while both
chat medians were slightly lower. NVFP4 mixed-length decode ranged from
231.40 to 234.39 tokens/s. The small BF16 margins and variance in the
NVFP4 results warrant more runs with interleaved fresh controls.

## Verification

The standalone split attention test uses shuffled pages, replaces the
current KV entries with NaNs and compares the entire updated cache with
the original BF16 bit patterns. It compares the rounded attention result
with vLLM FA2 for every context length from 1 through 1024 at both widths.
Width two pairs each length n with 1025 minus n. There were zero cache
differences and zero mismatches across 12,582,912 output elements.

The graph timing harness alternates the order of two libraries. Each
sample averages 12 replays of 36 attention calls with fixed inputs.
These timings exclude projections, host dispatch and token selection.

```sh
T=replays/benchmarks/native_stock
D=replays/evidence/agent-mix/decode-pages
I=src/plugins/devices/cuda/native/include
nvcc -O3 -std=c++17 -arch=sm_120f --shared -Xcompiler -fPIC -I"$I" "$T/split_decode.cu" -o split.so
python "$T/split_decode.py" split.so --batch 1
python "$T/split_decode.py" split.so --batch 2
# Build previous.so with the same command against the fddf6dc4 header.
python "$T/time_split_decode.py" previous.so split.so
python "$T/check_decode_pages.py"
```
