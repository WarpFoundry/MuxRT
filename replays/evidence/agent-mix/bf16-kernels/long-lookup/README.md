# Long lookup regression on RTX 5060 Ti

We used seed 9071453 for 32 new warehouse inventories and expected
answers. Each group contains one prompt of each length (463, 607, 751
and 895 tokens). We rotate order across eight groups so each position
gets each length twice. All requests generate 64 tokens even after the
answer terminator. Scoring uses the exact trimmed answer up to the
first end marker. A gain on another question cannot cover a lost
reference success. The set is independent of earlier tuning inputs but
uses the same question format. Reversing service order repeats the set.

## BF16 results

This is the installed projection-preview package on Qwen3-4B with
projection-cache-36. Both services use the [same protocol](../../four/client/stream/README.md),
full BF16 reductions, BF16 KV, greedy sampling, four slots, no pruning,
no prefix reuse and no speculative decoding. The baseline is vLLM 0.35.0.
First-token times include both the service and the client. Prefill
finishes at the last first token of each group. Decode counts tokens
subsequently delivered. Delivered counts all 2048 outputs.

| Order | Engine | Prefill tok/s | Decode tok/s | Delivered tok/s | Mean / P95 first token ms | Correct |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Native first | MuxRT | 6196.91 | 224.81 | 164.19 | 328.36 / 443.66 | 26/32 |
| Native first | vLLM | 5946.67 | 181.91 | 140.02 | 374.29 / 460.90 | 26/32 |
| vLLM first | MuxRT | 6184.93 | 224.25 | 163.80 | 328.89 / 445.16 | 26/32 |
| vLLM first | vLLM | 5906.15 | 181.82 | 139.78 | 370.37 / 467.77 | 26/32 |

Prefill was 4.21% and 4.72% higher for MuxRT. Decode was 23.59%
and 23.34% higher. All four runs returned identical answer text,
missing lookup/3, 5, 11, 14, 23 and 27. Native token IDs matched
across orders. Including generation past answer termination, 510 and
511 token positions differed from vLLM. This test establishes answer
retention for these tasks only.

## NVFP4 results

The same package and vLLM used the same Qwen3-4B-NVFP4 checkpoint
and the same prompt IDs as the BF16 panel. vLLM used its standard
compressed-tensors path. The scoring rule and request limits stayed fixed.

| Order | Engine | Prefill tok/s | Decode tok/s | Delivered tok/s | Mean / P95 first token ms | Correct |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Native first | MuxRT | 25897.06 | 456.87 | 389.98 | 78.69 / 105.49 | 13/32 |
| Native first | vLLM | 23446.84 | 439.54 | 374.09 | 93.47 / 117.92 | 13/32 |
| vLLM first | MuxRT | 25881.72 | 457.80 | 390.60 | 78.85 / 105.76 | 13/32 |
| vLLM first | vLLM | 23468.49 | 439.07 | 374.13 | 94.62 / 118.38 | 13/32 |

MuxRT gained 10.45% and 10.28% in prefill and 3.94% and 4.26% in
decode. Both engines answered the same 13 questions correctly in
each order. Two wrong answers differed in the first comparison and
one in the reverse comparison. MuxRT reproduced its own token IDs.
Both engines scored substantially lower than in BF16. This panel
cannot resolve the [three earlier misses](../../four/README.md)
on the asynchronous mixed workload.

## Reproduction

Follow the linked streaming environment setup. CLI is the installed
projection-preview executable and BF is the BF16 checkpoint directory.

```sh
T=replays/benchmarks/native_stock
e=replays/evidence/agent-mix/bf16-kernels/long-lookup
out=$(mktemp -d)
for tag in bf16-muxrt bf16-vllm bf16-reverse-vllm bf16-reverse-muxrt; do
    opts=()
    if [[ $tag == *muxrt ]]; then opts=(--binary "$CLI"); fi
    python "$T/client_burst.py" "$BF" "$out/$tag.json" --lookup-only --stream --seed 9071453 "${opts[@]}"
done
python "$T/check_client_burst.py" "$out" "$BF" bf16 --lookup-only --stream --seed 9071453
python "$T/check_client_burst.py" "$e" "$BF" bf16 --lookup-only --stream --seed 9071453
```

For the NVFP4 replay substitute nvfp4 for bf16 in the tags and checker
argument and use the NVFP4 directory FP in place of BF.

```sh
python "$T/check_client_burst.py" "$e" "$FP" nvfp4 --lookup-only --stream --seed 9071453
```

## Terminal-layer experiment

The [experimental patch](split/candidate.patch.gz) against c7610b66
separates the last layer's dense KV projection from the final queries
on the BF16 full-reduction path. The first layer compares the new
projection shapes with combined QKV before enabling the split. Shuffled
rotary positions on 128 pages matched the original kernel bit for bit.
The [service runs](split/tails.json) retained all one-token results
across nine shapes and seven trials per process. The first shape in
each process includes worker startup and stays outside the aggregates.

For eligible shapes the median of six warm sums decreased by 0.085%
and 0.333% for singles and by 0.165% and 0.325% for pairs. The first
use of each shape added 0.236% and 0.041% to single-request latency.
The first paired sums changed by +0.137% and −0.023%. Control widths
also moved by several tenths of a percent. This evidence is insufficient
to justify the additional kernel paths and probing in the default worker.

To reproduce, apply the patch in a separate checkout using
`gzip -dc "$e/split/candidate.patch.gz" | git apply -`. Build the dense
worker there with the same CUDA 13 configuration. Point ALT to a copy
of the CLI with the experimental worker. Run the following in the main tree.

```sh
python "$T/tail_replay.py" "$BF" "$CLI" "$ALT" "$out/tails.json" --projection
python "$T/check_split_projection.py" "$e/split/tails.json"
```
