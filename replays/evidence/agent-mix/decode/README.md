# Lossless vocabulary reads on Qwen3-4B

The [RTX 5060 Ti](../tiles/device.txt) has 32 MiB of L2. Reading the
151,936 × 2,560 BF16 vocabulary once consumes 777,912,320 bytes per
generated token. The [CUDA worker](../../../../extensions/dense-cuda/readout.cuh)
keeps the original allocation and uses 607,744 extra bytes for row masks.
Of 1,519,360 groups, 1,489,962 can be read in 384 bytes instead of 512.
That saves about 191 MB of requested weight reads per projection.
The reduction in actual DRAM traffic depends on caching.
The [real vocabulary test](vocabulary.txt) measured 1.827 ms before and
1.400 ms after encoding. Every score matched bit for bit. Both workers
matched all archived predictions and continuations. Six queued requests
shared a prefill step.

The rc22 Linux archive built with 08409a43 has SHA-256
`95106a5b6f7a10c6ffa2f6d00b2f25301112d0c6e437ec9c544cebbd22473875`.
The separate fast experiment uses the rc20 CLI with BF16 KV and
one BF16 term for W8 activations. The release keeps FP32 KV and
a second correction term. Both use the new vocabulary kernels.

## Three-pass medians

The [same W8 model](../channel/README.md) served 16 prompts, one active
request, 64 greedy tokens each, two 1,024-token KV slots and no prefix
reuse. Prompt rate divides input tokens by time to first token, including
the output head. Decode counts the 63 subsequent intervals per request.
The [internal traces](../tiles/README.md) time MuxRT service events
and vLLM engine events at different boundaries.

| Worker | First ms | Prompt tokens/s | Decode tokens/s | Wall output tokens/s | Plain /384 | Prefixed /384 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| vLLM 0.35.0 | 34.98 | 4,090 | 84.98 | 82.37 | 136 | 167 |
| rc22 | 58.09 | 2,463 | 88.84 | 83.33 | 135 | 168 |
| Fast experiment | 32.10 | 4,457 | 88.84 | 86.25 | 135 | 167 |

The external accuracy scores come from the frozen channel panel.
The stronger BF16 and vLLM reference on each panel sets floors of
136 and 168. Both workers miss the plain floor. The fast worker also
misses the prefixed floor. Scores only assess the first generated token,
with many invalid answers on the plain panel. Internal arithmetic differs
across engines. These measurements do not establish a quality-preserving
win at matched precision.

## Paired client timing

The [alternating 1 and 64 token protocol](../fused-input/README.md)
uses identical client timers and two fresh processes per engine in
vLLM, fast, fast, vLLM order. Four pass medians gave 32.82 versus
35.18 ms to first token, 88.27 versus 84.98 estimated decode tokens/s
and 85.72 versus 82.41 wall output tokens/s. The fast experiment led
on prompt rate by 7.17%, estimated decode by 3.88% and wall throughput
by 4.02%. Subtracting separate requests includes host overhead.

## Reproduction

Prepare panel.json and prefix.json as in the [channel replay](../channel/README.md).
From the repository root export W8 as the shared checkpoint path, VLLM
as the vLLM Python executable and BIN20, BIN21 and BIN22 as absolute
paths to the corresponding MuxRT binaries. Run the following commands
in a clean workspace. The scripts need the CUDA plugin build dependencies.

```bash
Z=replays/evidence/agent-mix/decode
bash "$Z/vocabulary.sh"
bash "$Z/replay.sh"
```

The vocabulary microbenchmark checks all 151,936 logits bit for bit
for one deterministic activation vector. It times 50 projections after
five warmups per layout using CUDA events. The CPU audit of the archived
runs is `python3 replays/benchmarks/native_stock/check_fused_input.py --readout replays/evidence/agent-mix/decode`.
It checks each worker against its own [prior arithmetic](../fused-input/README.md)
on all 768 predictions and 16 full generations. The rc22 serial and queued
runs must also match rc21 at 16 input lengths from 16 to 1,008 tokens.
