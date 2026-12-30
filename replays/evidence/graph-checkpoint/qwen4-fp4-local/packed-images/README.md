# First expert reads and host cache restores

On a single RTX 5060 Ti, the [route replay](../route-overlap/) found
large gaps before expert uploads. This separate service replay measures
host time in the cache itself. The original nine shards, BF16 activations,
first-route policy and 512-row plan stayed fixed. All 2,160 output IDs
and scores matched the archived worker. Each process made the same
number of first loads and host restores at every forward step.

## Service measurements

Each row is a separate instrumented process with five rounds. Each round
contains two warmups per length, then one measured prompt per length.
Cells show median TTFT in ms and subsequent decode tokens/s.

| Strategy in order | 16 | 128 | 512 |
|---|---:|---:|---:|
| copy | 172.31 / 57.69 | 728.70 / 51.82 | 2426.80 / 45.49 |
| move | 190.57 / 56.91 | 763.81 / 46.37 | 2461.46 / 46.74 |
| direct | 194.74 / 54.48 | 781.87 / 49.00 | 2551.50 / 42.03 |

The control copies a packed vector to the host cache. Move transfers
ownership after upload, then allocates and clears a new staging vector
on the next miss. Direct also transfers ownership but allocates uninitialized
storage. It requires checked reads of every byte before upload.

## What changed at 512 tokens

Each process had 397 first loads and 2,938 host restores over the five
measured prefills. Totals below are host wall times in ms.

| Strategy | Prepare and read | Cache insertion | Restore call |
|---|---:|---:|---:|
| copy | 817.07 | 257.34 | 3292.00 |
| move | 1893.28 | 0.46 | 3248.40 |
| direct | 7554.95 | 0.47 | 3269.74 |

Cache insertion became cheaper, but neither candidate improved median
TTFT at any length. The production path stays unchanged. All timings
include outliers. One direct prefill spent 6.31 s in preparation and
reads. A move prefill had 11.20 s TTFT with only 0.74 s in preparation
and reads. The host counters cannot explain the full tail. GPU work
can overlap host reads, and synchronous upload calls can wait for earlier
work. Disk and memory pressure were uncontrolled. The measurements
cannot isolate the cost of clearing memory or establish Flare parity.

## Reproduction

Run `bash check.sh` here. For a fresh replay use a clean worktree of
bebffee6 per arm. Set EVIDENCE to the absolute path of this directory,
WORK to an empty private directory and ARM to copy, move or direct.

```sh
gzip -dc "$EVIDENCE/$ARM.patch.gz" | git apply -
export EXPERT_LOG="$WORK/$ARM.txt"
export MUXRT_MODEL_PLUGINS="$WORK/plugins" MUXRT_CACHE="$WORK/cache"
export MUXRT_LOCAL_STORAGE=reference
bash extensions/mixed-moe/build.sh "$MUXRT_MODEL_PLUGINS" "$EVIDENCE/../routed-batches/a16.json"
"$HOST" import "$MODEL" "$WORK/deploy" --context-tokens 2048 --max-sessions 1
"$CLIENT" probe-muxrt 5 "$HOST" "$WORK/deploy" >"$WORK/$ARM.jsonl"
jq -es --rawfile raw "$EXPERT_LOG" -f "$EVIDENCE/summary.jq" "$WORK/$ARM.jsonl" | jq -c '.[]'
```

The worker embeds the absolute log path at build time and creates it
exclusively on first use. Changing it changes the binary hash. In
[binaries.sha256](binaries.sha256) measure denotes the copy control.
Client records replace the GPU UUID with GPU-0. Each space-delimited
worker row records committed tokens, pending tokens, first loads, host
restores, preparation and read ns, initial upload ns, restore ns,
insertion ns and the thread's input block count delta for the whole
forward. The latter includes other reads. Production binaries contain
no logging changes.
