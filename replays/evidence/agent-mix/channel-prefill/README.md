# Asynchronous channel W8 prefill

The Linux rc17 build (523e2f62, archive SHA-256
`a6acd8706b68bb338b4eea30978dfc09c49defbce617d7f106b72228f52f9af8`)
uses two shared code buffers per CUDA block. The next weight tile moves
alongside the activations while the current tile feeds the Tensor Cores.
A GPU test enumerates all 65,536 byte pairs to check expansion. The
grouped projection test covers signed extremes, residuals, tail rows,
packed and unpacked columns, and both sides of the prefill boundary.

## Single outstanding chat request

The [rc17 run](async.json.gz) uses the same RTX 5060 Ti 16 GiB and
[shared W8 files and prompts](../channel/README.md) as rc16 and vLLM.
One-token timing and the median 64-token rate use 16 prompts. The
384-item answer panel is timed separately.

| Engine | One-token mean ms | Median tok/s | Answer mean ms | Sampled MiB |
|---|---:|---:|---:|---:|
| rc16 | 166.52 | 67.88 | 213.95 | 5124 |
| rc17 | 96.71 | 73.37 | 123.22 | 5124 |
| vLLM 0.35.0 | 33.79 | 82.42 | 41.66 | 4922 |

All three 1,024-token passes, 16 first-token results and 384 prefixed
answers matched the prior MuxRT run. One-token latency fell 41.9% and
generation throughput rose 8.1%. MuxRT reached 89.0% of vLLM's rate,
below the 95% target. The runs were sequential on the same machine.

## Concurrent speech and chat

The [native service](dual-native.json.gz) uses priority 4 for speech,
priority 0 for chat and cooperative handoff. The [external services](dual-external.json.gz)
are vLLM 0.35.0 and faster-whisper 1.2.1 running in separate processes.
Both use the same W8 Qwen3-4B shards. Whisper uses the respective
[existing native and converted FP16 fixtures](../dual/README.md).
Each trial runs 16 chat generations of 64 tokens each. Scheduled speech
requests arrive every 300 ms starting at 225 ms within an 11.4 s
window, shorter than prior BF16 trials to keep both chat queues busy.
Each service runs three consecutive trials after warmup. Speech P99
uses nearest rank across 114 requests per arm, measured from scheduled
arrival to receipt. The chat rate runs through the last chat completion.

| Service | Median chat tok/s | Speech median ms | Speech P99 ms | Peak MiB |
|---|---:|---:|---:|---:|
| MuxRT rc17 | 69.21 | 27.31 | 36.73 | 5508 |
| vLLM + faster-whisper | 78.32 | 85.33 | 101.59 | 5222 |

Both arms reproduced their own isolated tokens for every chat request
and had zero word errors on the repeated JFK audio clip. Native speech
P99 was 63.8% lower. Chat throughput was 11.6% lower and sampled peak
memory 5.5% higher. These results include differences in speech kernels,
scheduling, precision and process structure. They cannot attribute the
latency difference to a single factor. More audio inputs and mixed
four-model comparisons are still needed.

## Reproduction

Use the [rc16 setup](../channel/README.md#reproduction) for the prefixed
panel and vLLM isolated JSON. Use the [dual adapter dependencies](../dual/README.md)
including the converted Whisper checkpoint and ASR library path. Set
`MODELS` to the directory with packed Qwen3-4B and original whisper-tiny,
and use a fresh two-model catalog with both packages prewarmed. Run from
the repository root with the rc17 executable.

```bash
T=replays/benchmarks/native_stock
export MUXRT_LOCAL_STORAGE=reference HF_HUB_OFFLINE=1
python3 "$T/channel_bench.py" native "$BIN" "$MODELS/Qwen3-4B" prefix.json async.json --split
for mode in native external; do
    ref=async
    flag=1
    if [[ $mode == external ]]; then ref=vllm; flag=0; fi
    MUXRT_COOPERATIVE_YIELD=$flag python3 "$T/dual.py" "$mode" "$BIN" "$CAT" \
        "$MODELS" "$JFK" "$VLLM" "$WHISPER" "$CONVERTED" "dual-$mode.json" \
        --period 300 300 300 --window-ms 11400 --channel "$ref.json"
done
gzip -n async.json dual-{native,external}.json
```

The checker reads the archived channel baseline in the sibling directory.
Run `python3 replays/benchmarks/native_stock/check_channel_prefill.py replays/evidence/agent-mix/channel-prefill`
to recompute [summary.json](summary.json) without GPU inference.
