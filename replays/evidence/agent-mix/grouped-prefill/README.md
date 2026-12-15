# Grouped KV reads and W8 prefetch on RTX 5060 Ti

The rc19 Linux archive built with the changes through 21adc18a has SHA-256
`68b2c04ffbd8558556bd1da80c3f95546feef4a46abc757017152e87b56e8403`.
The [hardware, timing definitions and comparison runs](../tiles/README.md)
and [W8 files and quality panels](../channel/README.md) are unchanged.
The rc19 process ran three warmed passes. The earlier rc18 and vLLM
measurements each have six passes from two processes.

| Engine | First token ms | Prompt tokens/s | Decode tokens/s | Wall output tokens/s |
| --- | ---: | ---: | ---: | ---: |
| rc18 | 67.48 | 2120.02 | 85.78 | 79.74 |
| rc19 | 62.36 | 2294.07 | 85.72 | 80.17 |
| vLLM 0.35.0 | 34.52 | 4144.83 | 84.99 | 82.46 |

The 4:1 query-to-KV ratio lets a block load one key and value for four
heads. The reduction preserves the 16-way FP32 partitioning used by
single-token decode. The W8 projection kernel uses 12 KiB of shared
memory per block, down from 18 KiB on a GPU with 100 KiB per SM.
It requests L2 prefetch for later columns without changing decode layout.

The phase measurements retain the FP32 versus BF16 KV difference and
different event boundaries. The separate wall measurements use the same
JSON request and response boundaries on both engines. Estimated decode
divides 1,008 by the difference between the summed durations of 64-token
and independent one-token requests. This estimate includes transport
and host overhead and cannot replace a matched event measurement.
Using the plain rc19 run, first-token wall time was 63.13 ms and estimated
decode reached 85.72 tokens/s. The archived vLLM split run gave 33.79 ms
and 84.90 tokens/s. Both use the same 16 speed prompts, independent of the
subsequent quality panel.

## Arithmetic experiment

The experimental runs used the rc18 CLI and a development worker with
the grouped and prefetch kernels. The W8 path skipped the low BF16
activation term in split, shared memory and MMA. This changed one of
16 generated sequences and one of 384 plain first-token predictions.
The prefixed panel preserved all first tokens. The two experimental
one-token timing passes averaged 39.12 and 39.31 ms respectively. These timings cover a
different arithmetic path and are excluded from release gates.

## Reproduction

Use the shared panel preparation and set BIN19 to the rc19 executable.

```bash
T=replays/benchmarks/native_stock
python3 "$T/phase_bench.py" native "$BIN19" "$W8" rc19.json
python3 "$T/channel_bench.py" native "$BIN19" "$W8" panel.json plain.json --split --repeats 1
python3 "$T/channel_bench.py" native "$BIN19" "$W8" prefix.json quality.json --split --repeats 1
gzip -n {rc19,plain,quality}.json
```

Audit the archived [summary](summary.json) from the repository root with
`python3 replays/benchmarks/native_stock/check_phases.py replays/evidence/agent-mix/grouped-prefill --candidate rc19`.
