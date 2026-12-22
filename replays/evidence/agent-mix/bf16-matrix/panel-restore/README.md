# L2-sized BF16 restoration panels

On RTX 5060 Ti we repeated the [isolated schedule](../isolated/README.md)
on SmolLM2-1.7B-Instruct with 4600 MiB, four slots, seed 93624173 and
the unmodified BF16 checkpoint. Both MuxRT builds selected single-copy
storage automatically. The cuBLAS and CUTLASS builds used the same
settings. Early stream deliveries are excluded from decode counts.
Peaks use 20 ms sampling and can miss transients. Only MuxRT enforces
the planning budget.

The files under `order/` compare 3fa713a8 with f3845e58 in old, new,
reverse-new, reverse-old order. Each pair used eight measured bursts
after warmup. All 2048 generated IDs matched across the four runs.
Input throughput improved by 9.14% and 9.60%. Both paired 95% intervals
for decode changes include zero. The sampled peak was 3790 MiB throughout.

| Order | Input old / new tok/s | Decode old / new tok/s |
|---|---:|---:|
| Forward | 6580.04 / 7181.38 | 514.13 / 512.18 |
| Reverse | 6472.39 / 7093.67 | 509.55 / 510.00 |

The separate vLLM 0.35.0 comparison ran vLLM, f3845e58, f3845e58, vLLM.
Both orders fail the input gate. MuxRT and vLLM answered the same 21/32
correctly. One token differed before EOS on add/1. Sampled peaks were
3790 MiB and 4552 MiB respectively. Input includes scheduling through
first output delivery. The two experiments have separate process runs.
The change in the vLLM gap from previous experiments cannot all be
attributed to this optimization.

| Order | Input M/V tok/s | Decode M/V tok/s | End-to-end M/V tok/s |
|---|---:|---:|---:|
| Forward | 7125.49 / 8106.13 | 512.92 / 436.06 | 484.70 / 421.74 |
| Reverse | 7141.32 / 8559.24 | 514.84 / 436.30 | 486.50 / 422.22 |

## Recheck

Use the linked environment and set SM to the local checkpoint directory.
The last command exits 1 on the input regression.

> Historical example retired. See revision 795d1c3a for the original procedure.
