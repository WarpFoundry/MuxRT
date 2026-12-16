# L2 panel tuning and optional prefill views

## Single-copy restoration

RTX 5060 Ti 16 GB, CUDA 13, SmolLM2-1.7B-Instruct, original BF16 weights
and KV, full reductions, four 1024-token slots, greedy sampling, no
pruning, prefix reuse or speculation. Both builds used CUTLASS and
FlashInfer activation headers, MUXRT_CPU_PLACEMENT=pair and a 4600 MiB
limit. Neither enabled extra prefill views. Old is 1b920409 and new is
348b598e. The host and checkpoint stayed fixed.

Each cell is the mean time from client submission until every request
delivered one token, over 24 bursts. Run fresh workers in old, new,
new, old order. For each row below in order, take all three groups of
512-token inputs of the specified width from activity_trace.panel(model, 1)
and truncate each sequence to the listed length. Run the entire schedule
once for warmup and four more times with client_burst.streamed and
service(fixed_tokens=1, budget=4600). These cases repeat prompts.

| Width × tokens | Old ms | New ms | Reduction |
|---|---:|---:|---:|
| 1 × 96 | 18.382 | 17.622 | 4.14% |
| 1 × 160 | 24.881 | 24.149 | 2.94% |
| 1 × 224 | 29.028 | 28.715 | 1.08% |
| 1 × 288 | 30.231 | 29.658 | 1.90% |
| 1 × 263 | 29.902 | 29.339 | 1.89% |
| 1 × 320 | 33.731 | 33.060 | 1.99% |
| 1 × 352 | 36.608 | 36.161 | 1.22% |
| 1 × 384 | 37.623 | 36.994 | 1.67% |
| 1 × 448 | 43.781 | 43.296 | 1.11% |
| 1 × 512 | 48.173 | 47.209 | 2.00% |
| 4 × 72 | 30.683 | 30.164 | 1.69% |
| 4 × 80 | 34.155 | 33.286 | 2.55% |

All 216 first tokens agreed across all four runs. Both builds sampled
at 3790 MiB. These measurements exclude cold calibration and cannot
establish decode performance or task accuracy.

## Optional cache under automatic placement

Build 181632e1 used the same hardware, precision, four slots, CPU
placement and budget above. Set `bf16_prefill_cache` to true in the
installed plain plugin, leaving `bf16_single_copy` unset. Follow the
[SmolLM2 sequence replay](../terminal/README.md#replay) with the same
seed, version of vLLM and process order. The host placed single-copy
storage with prefill-attention-19. The 608 MiB increase from the
[previous native run](../terminal/README.md) kept the 20 ms sampled
process-group peak at 4398 MiB versus 4552 MiB on vLLM. Production
defaults keep these additional views disabled.

| Launch order | Input tok/s, MuxRT vs vLLM | Gain % [paired 95% interval] | Decode tok/s, MuxRT vs vLLM | Gain % [paired 95% interval] |
|---|---:|---:|---:|---:|
| vLLM first | 9079.42 / 8821.69 | 2.92 [−0.45, 6.15] | 524.84 / 437.38 | 20.00 [19.55, 20.42] |
| MuxRT first | 9154.75 / 8153.80 | 12.28 [6.69, 18.80] | 527.94 / 435.73 | 21.16 [20.29, 22.09] |

Input includes delivery of all first tokens on separate one-output
requests. The large change in vLLM input throughput between orders
accounts for much of the spread. The first order misses the input
target. Mean time to first token was slightly higher for MuxRT in both
orders. Both engines retained the same 21 of 32 exact answers. One token
on add/1 differed before EOS. Across native builds, all 32 isolated
tokens and all 2048 streamed tokens per order matched the previous run.

This check of the archived reports should exit 1.

```sh
T=replays/benchmarks/native_stock
R=replays/evidence/agent-mix/bf16-matrix/alternate/panels/views
python "$T/check_client_burst.py" "$R" "$HOME/models/SmolLM2-1.7B-Instruct" bf16 \
  --engine-target --isolate-first --budget-mib 4600 --seed 93624173 \
  --sequence-profile extensions/dense-cuda/plain/plugin.json
```
