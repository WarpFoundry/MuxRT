# Sharing long BF16 input projections

The [4600 MiB diagnostic](../panel-tuning/README.md#mixed-lengths-on-smollm2)
exceeded its comparison ceiling on vLLM. We retained that result and
chose a separate 4864 MiB test before collecting the new comparison.
MuxRT enforces this limit at planning time. Both process groups use
20 ms sampling and can miss transient peaks. No device cap is enforced
on vLLM.

## Why test larger openings?

On the earlier pinned 19-view plan, CUPTI showed two projection passes
for four requests. In separate diagnostic runs with one output per
request, the four 291-token prompts used two 582-row passes. BF16
weight materialization kernels summed to 21.2 ms out of the 112.1 ms
client interval. For 531 and 771 tokens per prompt, the same kernels
summed to 22.7 and 23.0 ms. These are two measured bursts per length,
including trace overhead. They motivated trying a shared input pass.

The worker at b466e695 can share projections across all four fresh
prompts on both 1024-channel grouped-query and 2048-channel multi-head
BF16 plans. Attention runs on separate causal regions. A limit of 896
reserves 3584 input rows compared with the default 2048. The readout
still produces one result per prompt. A four-session CUDA regression
compared batched outputs against isolated requests for Qwen3-0.6B
and SmolLM2-1.7B-Instruct, including four simultaneous 896-token
prompts, three unequal lengths and a request exceeding the limit.

## Configuration

The RTX 5060 Ti replay used SmolLM2-1.7B-Instruct, the same BF16 model
and tokenizer files, full reductions, BF16 KV, 1024-token slots,
four requests at once, greedy sampling, 64 output tokens, no pruning,
no prefix reuse and no speculation. Both native installations pinned
single-copy storage with 24 attention views. One retained the default
128-token threshold and the other set bf16_opening_limit to 896.
The checker verifies the imported descriptor hashes, worker identity,
resolved candidate limit, layout and workload.

The control ran once. We then ran the candidate, vLLM 0.35.0, vLLM
again and the candidate again, each in a new process. Each run used the
same 128 previously measured questions over 32 streamed bursts after
warmup. Input ends on delivery of the last first token in each burst.
Decode counts only deliveries after that boundary. Earlier decode work
can contribute to the input interval. Mean time to first token weights
every request equally.

## Results

| Service | Input tok/s | Decode tok/s | Mean first token ms | Peak MiB |
|---|---:|---:|---:|---:|
| MuxRT default threshold | 11552.32 | 473.10 | 109.69 | 4558 |
| MuxRT shared first | 12082.70 | 474.53 | 137.27 | 4622 |
| vLLM second | 12704.32 | 406.84 | 109.55 | 4598 |
| vLLM first | 12696.24 | 406.38 | 113.44 | 4606 |
| MuxRT shared second | 12058.64 | 475.12 | 137.54 | 4622 |

| Total input per burst | Default input tok/s | Shared input forward / reverse | vLLM input forward / reverse |
|---:|---:|---:|---:|
| 263 | 8866 | 8955 / 8850 | 9090 / 8656 |
| 1164 | 10434 | 11760 / 11725 | 12312 / 12741 |
| 2124 | 11889 | 12274 / 12277 | 13000 / 12939 |
| 3084 | 12120 | 12449 / 12424 | 13101 / 13029 |

The 291-token prompts benefited most from combining work. Across the
whole panel, the larger opening raised input throughput 4.4–4.6% over
one control run and increased mean first-token latency by about 28 ms.
It remains opt-in. Input throughput missed vLLM by 4.89% and 5.02%.
Decode improved by 16.64% and 16.91% against vLLM. Neither order meets
the joint performance objective.

All runs solved the same 17 short and 7 long questions. Both widened
runs reproduced all 8192 control IDs. Twelve first tokens differed
between the two engines in each order. The low absolute scores limit
general accuracy conclusions.

## Replay

Use the [same build and environment](../prefill-views/README.md#replay).
Install both [pinned options](../../../../../extensions/dense-cuda/README.md#single-copy-bf16-projection-storage)
in the plain plugin for both CLIs. The candidate additionally sets
bf16_opening_limit to 896. Use the stock sequence profile for both.
Run terminal_answers.py with seed 61592714 and --budget-mib 4864,
passing --binary only for native runs. The archived check below exits
1 because both orders miss the input performance gate.

```bash
T=replays/benchmarks/native_stock
D=replays/evidence/agent-mix/bf16-matrix/shared-openings
python "$T/check_terminal_answers.py" "$D" "$SM" extensions/dense-cuda/plain/plugin.json \
    --seed 61592714 --budget-mib 4864 --opening-limit 896 --by-size
```
