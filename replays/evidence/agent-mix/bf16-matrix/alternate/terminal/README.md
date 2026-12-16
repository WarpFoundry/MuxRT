# Shared terminal projection replay

MuxRT 85a257b2 and vLLM 0.35.0 on one RTX 5060 Ti 16 GB, CUDA 13.
The native release used CUTLASS, FlashInfer activation headers and
MUXRT_CPU_PLACEMENT=pair. vLLM inherited the full CPU set. Both ran
original BF16 weights and KV, full reductions, greedy decoding, four
1024-token slots, no pruning, prefix reuse or speculation. Run order
was vLLM, MuxRT, MuxRT, vLLM in fresh processes for each checkpoint.

| Checkpoint and order | Isolated input tok/s, native vs vLLM | Gain % [paired 95% interval] | Decode tok/s, native vs vLLM | Gain % [paired 95% interval] | Sampled peak MiB, native vs vLLM |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B forward | 38584 / 34362 | 12.29 [9.66, 15.37] | 1129.5 / 940.1 | 20.15 [19.04, 21.23] | 1742 / 2068 |
| Qwen3-0.6B reverse | 38810 / 34460 | 12.63 [10.57, 14.86] | 1144.4 / 937.5 | 22.07 [20.53, 23.56] | 1742 / 2068 |
| SmolLM2-1.7B-Instruct forward | 8664 / 8684 | −0.23 [−5.12, 6.10] | 528.2 / 436.6 | 20.97 [20.25, 21.71] | 3790 / 4552 |
| SmolLM2-1.7B-Instruct reverse | 8764 / 8745 | 0.22 [−4.89, 5.68] | 524.0 / 437.1 | 19.88 [19.28, 20.54] | 3790 / 4552 |

Input includes delivery of all first tokens in separate one-output
requests. Decode counts tokens delivered after the last row started
in 64-token streams. Process-group memory sampling every 20 ms can miss
transient peaks. The common budget also constrains native plan selection.

Each pair retained the same correct answers, 24/64 on Qwen3 and 21/32
on SmolLM2. Before EOS one row differed per comparison. Including
post-EOS tokens, 16 and 18 Qwen3 rows and one SmolLM2 row per order
differed. This small panel cannot establish general accuracy parity.

Qwen3 passes the point estimates. One input interval crosses 10%.
Compared with the [previous replay](../README.md#packed-opening-within-the-two-span-workspace),
native input rose about 1.4–2.1% and vLLM also varied. All 4096 native
output tokens per order were unchanged. SmolLM2 misses the input target.

## Replay

From the repository root, with both original model directories installed,
run the commands below. The second check should exit 1 for throughput.
To collect fresh results use client_burst.py MODEL OUTPUT.json with
the corresponding options after --engine-target and --stream.
Supply --binary PATH_TO_MUXRT on the native runs only. Preserve the four
filenames in each directory without the gzip suffix.

```sh
T=replays/benchmarks/native_stock
R=replays/evidence/agent-mix/bf16-matrix/alternate/terminal
python "$T/check_client_burst.py" "$R/quality" "$HOME/models/Qwen3-0.6B" bf16 \
  --engine-target --isolate-first --budget-mib 2068
python "$T/check_client_burst.py" "$R/smol" "$HOME/models/SmolLM2-1.7B-Instruct" bf16 \
  --engine-target --isolate-first --budget-mib 4600 --seed 93624173 \
  --sequence-profile extensions/dense-cuda/plain/plugin.json
```
