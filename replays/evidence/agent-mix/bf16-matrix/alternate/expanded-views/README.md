# BF16 measured views across all projection sites

The RTX 5060 Ti 16 GB ran CLI b95e76b0 and native CUDA worker
fa4f3a71 with CUTLASS and FlashInfer headers. We used the same
[stock checkpoint protocol and metric definitions](../sglang/README.md)
and SGLang 1.0.0. No pruning, speculation, quantization, prefix reuse
or reduced BF16 matmul reductions. The opt-in native profile pins
single-copy storage and probes 263 prefill rows. Decode always reads
the packed lossless weights. The cap was chosen using prior memory
measurements. These are explicitly configured layouts. The default
resolver does not automatically pick these caps.

## Four simultaneous requests

Each cell lists MuxRT followed by SGLang. The two services ran
separately with identical input IDs. Each order contains eight measured
bursts of four prompts, with one-token and 64-token runs interleaved.

| Model | First engine | Input tok/s | Gain | Decode tok/s | Gain | Peak MiB | Exact / 32 |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | SGLang | 29089.80 / 15662.46 | 85.73% | 1262.27 / 1081.10 | 16.76% | 2574 / 2884 | 17 / 17 |
| Qwen3-0.6B | MuxRT | 30144.29 / 14864.40 | 102.80% | 1294.14 / 1079.75 | 19.86% | 2574 / 2884 | 17 / 17 |
| SmolLM2-1.7B-Instruct | SGLang | 10106.22 / 9283.03 | 8.87% | 526.13 / 449.36 | 17.08% | 5294 / 5328 | 21 / 21 |
| SmolLM2-1.7B-Instruct | MuxRT | 10268.72 / 9040.88 | 13.58% | 527.34 / 449.14 | 17.41% | 5294 / 5328 | 21 / 21 |

Qwen3 passed the four-way gate in both orders. All visible outputs
matched through EOS. Some forced continuations after EOS differed.
SmolLM2 missed the 10% input target in the first order. Its paired
95% interval for this gain was 7.24–11.03%. The add/1 output differed
before EOS in both orders. The same tasks passed on both engines.
All native token sequences, including forced continuations, matched
the prior native [stock layout runs](../sglang/README.md) in each order.
The 32 questions provide limited accuracy coverage.

## Reproduce

Use the original installed plugin descriptors as the starting point.
In a separate installation, set `bf16_single_copy` and `bf16_prefill_cache`
to true, `bf16_prefill_probe_tokens` to 263, and `bf16_prefill_max_mib`
to 840 for qk-norm or 1504 for plain. Keep the repository descriptors
unchanged. Use a fresh shared MUXRT_CACHE and the commands in the
[reference replay](../sglang/README.md#replay) with the same 4096 and
6144 MiB budgets respectively. To audit the compressed results directly
run the following from the repository root. The SmolLM2 check should
report a missed engine target.

```bash
T=replays/benchmarks/native_stock
E=replays/evidence/agent-mix/bf16-matrix/alternate/expanded-views
check_panel() {
    python "$T/check_client_burst.py" "$E/$1" "$HOME/models/$1" bf16 \
        --sglang --engine-target --isolate-first --width 4 --seed 93624173 \
        --budget-mib "$3" --sequence-profile "extensions/dense-cuda/$2/plugin.json"
}
check_panel Qwen3-0.6B qk-norm 4096
check_panel SmolLM2-1.7B-Instruct plain 6144
```

## Restart and memory pressure

Use `python "$T/bf16_view_restart.py" "$APP/bin/muxrt" "$MODEL" restart.json --budget-mib "$BUDGET"`
with the same installed settings. Each restart archive records eight
timed samples and additional corruption and smaller-grant checks.
Every measured placement used its complete grant. Qwen3 median load
time fell from 968.02 ms to 847.82 ms on a cache hit and SmolLM2 from
1728.41 ms to 1566.19 ms. Reducing the available pool to one MiB below
the selected peak reduced the Qwen3 arena from 840 to 836 MiB and the
SmolLM2 arena from 1504 to 1496 MiB. Both workers remeasured the
smaller placement, reused it on restart and recovered the original
measurements when capacity returned.
