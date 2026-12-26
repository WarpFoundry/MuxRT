# Packed opening admission under a row limit · 26 December 2026

With four requests ready together and a 256-row limit, reducing three
prefill launches to two improved median group completion for the mixed
cases. The second request waited longer. Keep the native capacity and
FIFO default when there is no tighter budget.

The experiment adapts the distinction between per-row and packed capacity
in [Hyperflare graph selection](https://github.com/NVIDIA/hyperflare-inference/blob/22853e7540442a10958619f8ce3394e18d464ea2/helios/src/model/catalog.rs#L464-L493).
MuxRT compares the number of remaining FIFO rounds after each feasible
extension of the mandatory prefix. It uses an eight-request window at
most. It does not reserve future rounds. The dispatcher checks time and
memory again and drops the entire extension if necessary.

## Results

Qwen3-0.6B BF16 single-copy worker, RTX 5060 Ti 16 GiB, driver 595.112.07,
one native runtime and four sessions. Full uses the original 2,048-row
budget. Prefix and pack use the same artificial 256-row ceiling. Input
IDs are deterministic, with eight greedy output tokens per request.
The four prompts arrive in one JSON array in [grouped.jsonl](grouped.jsonl).
Times below are milliseconds.

| Shape | Input lengths | Full median | Prefix median | Pack median | Row 1 wait p95, prefix → pack |
|---|---|---:|---:|---:|---:|
| 0 | 128,192,64,64 | 35.44 | 41.74 | 38.11 | 6.35 → 8.11 |
| 1 | 32,256,96,128 | 35.97 | 45.31 | 39.24 | 4.69 → 9.12 |
| 2 | 128,192,64,32 | 35.47 | 40.87 | 39.84 | 6.35 → 8.18 |
| 3 | 64,64,64,64 | 29.98 | 29.92 | 29.93 | 0.03 → 0.03 |

All 72 mixed groups under pack used two launches. Prefix used three.
Full used one. The uniform control used one in every mode. In
[separate.jsonl](separate.jsonl) requests arrived on individual lines.
Only six of the 72 mixed groups under pack used two launches. The rest
used three. Median differences from prefix were below 0.04 ms for all
four shapes. The scheduler never waits for new arrivals to improve packing.

## Reproduce

Build a native release host with scheduler and decoder-chat features and
install the dense CUDA worker with cuBLAS support. Run from the repository
root with Bash and jq.

```sh
bash replays/benchmarks/decoder_panel/packed-openings.sh "$HOST" ~/models/Qwen3-0.6B > grouped.jsonl
bash replays/benchmarks/decoder_panel/packed-openings.sh "$HOST" ~/models/Qwen3-0.6B --separate > separate.jsonl
```

The script runs full, prefix and pack, then reverses the order. Each process
receives 13 rounds per shape. The first warms the worker. For each submission
method the script compares all 208 sequences across the six runs, including
warmups. Tokens matched in both experiments. This tests consistency on
synthetic inputs. It does not measure answer accuracy or compare engines.

Each record contains the opening groups by zero-based request index,
elapsed microseconds from earliest acceptance to last finish and per-request
wait to first dispatch. Median uses the middle two of 24 observations,
p95 the 23rd. Request 1 is the second arrival.
