# Unequal prompt lengths at concurrency two

The rc34 CLI ran the [same public checkpoints](../recipe-pairs/README.md)
and the same three-trial timing protocol with a fresh vLLM 0.35.0
FlashInfer control. The synthetic inputs cycle or truncate token IDs from
the chat fixture. They test numerical agreement, not task accuracy.

Paired input lengths were 1/95, 255/8, 15/512, 768/16, 17/959,
960/32, 511/513 and 960/960. Each request generates 64 tokens.

MuxRT has 128 writable 16-token pages (288 MiB). vLLM reserves a null
block in its BlockPool. Requesting 291 MiB gives it 129 blocks with
128 writable. With 288 MiB on both sides the reference emitted only
one token per step after step 49 of the last pair, and its forced
continuations differed on NVFP4. Those trials are excluded from the
comparison. The checker requires two active rows at every output step.

| Engine | BF16 prefill | BF16 decode | NVFP4 prefill | NVFP4 decode |
|---|---:|---:|---:|---:|
| vLLM | 5863.60 | 95.23 | 21197.18 | 223.03 |
| rc34 | 5549.66 | 95.57 | 18356.86 | 228.24 |
| Shared prefill | 5828.03 | 95.82 | 19906.61 | 228.20 |

All rates are median tokens/s. The previous worker split small prompts
out of a larger projection. One BF16 and two NVFP4 continuations differed
from the control. With full-window projections kept together, every
continuation matched. Prefill still trails the control for this workload.

```sh
T=replays/benchmarks/native_stock
python "$T/length_panel.py" "$MODEL" > lengths.json
python "$T/check_length_pairs.py" replays/evidence/agent-mix/length-pairs
```

Run phase_bench.py with `--pairs --audit-config --repeats 3 --pair-panel lengths.json`.
Use `--vllm-block-size 16 --vllm-bf16-reduction observe --vllm-dtype bfloat16 --vllm-kv-mib 291`
on the reference. The optional `--require-gains` check rejects a tie
or loss in either phase.
