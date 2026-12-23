# Two sessions with partial prefill tiles

On 24 December 2026 we tested direct Qwen3.5 BF16 imports on one RTX 5060 Ti
with the a61f45d6 host and 47be4d4e hybrid worker. The binaries match the
[tied vocabulary test](../tied-allocation/). The context was 1024 and each
deployment had two slots. The memory cap disabled optional projection views.

| Size | Resident MiB | Per session MiB | Shared work MiB | Two-slot budget MiB |
|---|---:|---:|---:|---:|
| 0.8B | 1,903 | 35 | 16 | 1,989 |
| 2B | 4,061 | 35 | 16 | 4,147 |
| 4B | 8,519 | 91 | 16 | 8,717 |

These are admission budgets, not measured GPU peaks. The previous
base-budget.sh counted one slot and failed to resolve the 0.8B import
at 1,954 MiB. The new calculation leaves single-session budgets unchanged.

Use the [timing prompts](../../hyperflare-baseline/samples.json) with
check-fragments.sh after applying base-budget.sh to each fresh import.
The script compares eight serial requests at a cap of 512 with the same
requests batched in pairs in both orders, with caps between 1 and 15.
Each request generates three greedy tokens and returns log probabilities.
We retained the 4B capture from the initial run and repacked it using the
same trace filter as the repeated 0.8B and 2B runs.

All 48 paired requests matched their serial references, including all
144 generated IDs and log probabilities. Per model, 866 of 918 prefill
steps ran at batch width two. All 32 subsequent decode steps advanced
the expected cache position.

Run `bash recheck.sh` to verify both orders, per-request prefill limits,
participation in two-slot prefill, decode progress and exact responses.
Step counts include one entry per participating request. They do not
measure GPU parallelism or throughput. This is a MuxRT consistency check
without a third-party baseline.
