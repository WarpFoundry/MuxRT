# Qwen3-4B with concurrent Whisper-tiny requests

On 2026-12-15 the RTX 5060 Ti 16 GiB (driver 595.112.07) ran the rc12
controller with the same imported workers as the [storage replay](../storage/README.md).
The external deployment used vLLM 0.35.0 and faster-whisper 1.2.1
(CTranslate2 4.9.3) in independent processes on that GPU.

## Findings

| Metric | MuxRT | vLLM + faster-whisper |
|---|---:|---:|
| Chat tokens/s, speech every 3 s | 45.52 | 47.87 |
| Speech maximum, 18 arrivals | 41.01 ms | 109.72 ms |
| Chat tokens/s, speech every 300 ms | 43.62 | 45.83 |
| Speech P99, 180 arrivals | 94.24 ms | 222.69 ms |
| Speech maximum, 180 arrivals | 128.28 ms | 229.12 ms |
| Sampled peak, stress | 8,996 MiB | 8,688 MiB |

[Audited results](summary.json) show lower speech tail latency with
a chat throughput and memory cost. At the measured external peak, a 20%
reduction would require at most 6,950.4 MiB. The tied BF16 Qwen3-4B tensors
alone occupy 7,672.25 MiB. Keeping that entire representation resident
cannot meet this pair's memory target.

The [independent controller check](independent.json.gz) had median
speech latency 70.31 ms and a maximum of 74.62 ms across 60 stress
requests. Shared scheduling had a lower pooled median of 31.93 ms and
a higher maximum of 128.28 ms across 180 requests. The unequal samples
do not establish a worst-case advantage for either controller.

In each native stress trial the slowest speech request arrived within
30 ms of a chat submission. The overlap warrants a prefill timing test.
The client timestamps cannot identify the GPU operation in progress.

All speech replies had zero normalized word errors. Each engine matched
its own isolated tokens. Across engines all 16 first tokens agreed and
8 of 16 complete sequences agreed. The [earliest divergence](../../native-multi/Qwen3-4B/earliest.json)
was previously checked against FP64. The other differences remain
ungraded. These two-model results do not qualify the four-model target,
diffusion or Omni.

## Scope and timing

One client submits the next generation when the previous reply arrives.
All 16 [prompts](../../native-multi/README.md) generate 64 greedy tokens
each, ignoring EOS. Both engines have two session slots, 1,024 positions
per session, prefix caching disabled and BF16 weights. MuxRT uses FP32 KV.
The vLLM worker used 288 MiB BF16 KV. Its startup log confirmed 2,048
positions in every measured run. A separate [capacity pilot](pilot-160.json.gz) using 160 MiB
provided only 1,088 positions and is excluded.

The second client sends the [JFK clip](../../whisper-tiny/README.md)
from 225 ms through an 18 s window every 3 s or 300 ms. Both receive
the same base64 PCM16 and use English greedy transcription. MuxRT gives
speech priority 4 and chat priority 0. Four warm requests precede each
two-panel run. Trials ran native/external, external/native, native/external.
Trial two reversed the order of arrival rates. The final independent run
used a separate MuxRT controller per worker and serves as a diagnostic.

* Latency runs from scheduled arrival through receipt of a full JSON line.
  MuxRT returns speech tokens, decoded by the client after timing.
  Faster-whisper returns text. The external arm includes Python adapter
  overhead. No claim about isolated GPU kernel time follows.
* Aggregate speech quantiles pool all three trials per arm using nearest
  rank for P99. Six arrivals per regular trial make its P99 the maximum.
  Repeated audio cannot establish accuracy across speakers or domains.
* Chat throughput divides 1,024 tokens by last chat completion. Request
  rate counts all validated replies through final completion. These are
  medians of three trials on this schedule. Throughput at higher chat
  concurrency remains unmeasured.
* Peak device bytes sum process groups through NVML sampled approximately
  every 20 ms during resident work. Reported peaks are medians of per-run
  sampled maxima. Short peaks and startup allocations can be missed.

## Reproduction

Use the [six-plan setup](../preparation/README.md), its saved catalog, the
[FP16 conversion](../../whisper-tiny/README.md) and two Python environments
for the baseline engines. The caller's Python needs NumPy and tokenizers.
The catalog must point to the same checkpoint files used by the external
arm. The host benchmark constructs two-plan subsets beside the catalog.

```bash
T=replays/benchmarks/native_stock
export MUXRT_LOCAL_STORAGE=reference
export ASR_LD=/path/to/cuda12/lib
"$T/run_dual.sh" "$ARCHIVE/bin/muxrt" "$DEPLOY/resolved.json" "$MODELS" "$JFK" \
  "$VLLM_PYTHON" "$WHISPER_PYTHON" "$CT2_TINY" "$NEW_RESULTS"
python3 "$T/check_dual.py" replays/evidence/agent-mix/dual
```

The [offline check](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/check_dual.py)
validates file and engine consistency, prompt identities, exact per-engine
outputs against historical isolated runs, transcription word errors,
request timing, coverage and sample counts. [Shard hashes](weights.json)
were checked separately on this machine. The [runner](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/run_dual.sh)
automates the individual launches and performs the file audit up front.
