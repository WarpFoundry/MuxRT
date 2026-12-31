# Expert restores by phase

The installed native stream probe reports `host_restores` for each request.
The prefill field sums host image restores up to the first generated token
across all prompt chunks. Decode sums all later steps. Neither includes a
verification replay. Multiply by `slot_bytes` for logical weight payload.
This excludes initial placement, promotion swaps and other copies. It does
not measure physical bus traffic, transfer overlap or time spent waiting.
The existing `loads` field counts new loads and can stay zero throughout.

On the RTX 5060 Ti we ran 90 requests against the same input cache plan
and original checkpoint in one process. The first 45 replay the start of
the [production control](../aligned-prefill/). The first 21 use a fixed
prompt per length for seven cycles. The next 24 are distinct development
questions with one generated token. The last 45 replay the archived
input-cache schedule with two warmups and a different measured prompt
per round at each length. The same first-route placement carries across
all groups. Workload and order both differ. These observations cannot
isolate a causal speed gain from any placement policy.

Run `bash check.sh` to verify the archived counters, first 45 outputs
and [report](report.json). For a fresh replay with CUDA_HOME set and
nlohmann/json available to the compiler, use the original layout and
development panel on this revision.

```sh
systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 \
    bash replay.sh "$MODEL" "$LAYOUT" "$QUESTIONS"
```

## Results

Each pair gives the median for repeated / rotating prompts over five
measured requests. Decode payload covers 15 steps combined.

| Prompt tokens | Prefill MiB | Decode MiB | First step ms |
|---:|---:|---:|---:|
| 16 | 0 / 286.88 | 0 / 86.06 | 30.45 / 61.02 |
| 128 | 52.31 / 789.75 | 32.06 / 118.13 | 147.11 / 204.09 |
| 512 | 798.19 / 1316.25 | 94.50 / 97.88 | 607.27 / 630.87 |

For the 24 development prompts median prefill restored 1,577 expert
images (2,661.19 MiB). All 90 requests had zero new file loads. The first
45 matched control token IDs, winning scores, resident hits, new loads
and allocated expert bytes. Future placement trials should report both
changing inputs and repeated inputs under the same initial placement.
