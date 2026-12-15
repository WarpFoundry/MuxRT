# Loading dense and Omni CUDA weights

On 2026-12-15 we compared the rc9 workers with workers built from
7e6accd9 on an RTX 5060 Ti 16 GiB and local NVMe storage. The host and
deployment were identical. Each fresh process reserved the same private
device pool before the timed load call. The [raw records](paired.json)
include worker and package hashes, tokens, timings and memory receipts.

| Model | File access | rc9 median | Parallel median | Change |
|---|---|---:|---:|---:|
| Qwen3-4B | Disk | 4.581 s | 1.842 s | −59.8% |
| Qwen3-4B | Cached | 1.341 s | 0.818 s | −39.0% |
| Qwen2.5-Omni-3B | Disk | 5.821 s | 2.435 s | −58.2% |
| Qwen2.5-Omni-3B | Cached | 1.611 s | 0.972 s | −39.7% |

Three pairs per model used old/new, new/old, old/new order. Each arm
loaded after advising Linux to discard pages on temporary, verified copies
and again after reading those files. Process read_bytes increased by
8.04 GB for Qwen and 9.41 GB for Omni on disk runs and by zero on cached
runs. Each load reproduced the stored reference tokens for one prompt
per model. Device pool usage and grants stayed identical. Host staging
can reach 16 MiB per loading worker. Timings exclude import, resolution,
pool preparation, fixed_ready and generation. These are internal comparisons
with a small sample on one machine.

## Reproduction

Use the [rotation setup](../residency/README.md) to create DEPLOY with
the old archive. Set TMPDIR to a disk with room for a private package copy.
The offline checker uses only Python's standard library.

```bash
T=replays/benchmarks/native_stock
python3 "$T/load_bench.py" "$OLD" "$NEW" "$DEPLOY" "$MODELS" "$JFK" paired.json
python3 "$T/check_loading.py" paired.json
```

## Service rotation on the packaged build

The Linux rc10 archive has SHA-256
`0412bc4137a638fd9a0d255815b450740b7f22072abdc83f0195ca163099de79`.
Run the [six-model script](../residency/README.md#reproduction) twice
with a new deployment and a dedicated MUXRT_CACHE, retaining both between
passes. Both traces matched rc9 on all twelve outputs and post-response
residency states. Prewarming five workers precedes the timed requests.

| Request seconds | [rc9 populated](../residency/rotation.json) | [rc10 empty](empty.json) | [rc10 populated](populated.json) |
|---|---:|---:|---:|
| First Omni | 5.504 | 41.312 | 4.214 |
| Resident Omni | 0.357 | 0.355 | 0.356 |
| Returning Qwen3-4B | 7.612 | 4.779 | 4.972 |
| Returning Qwen3-0.6B | 0.849 | 1.514 | 0.640 |

Each column represents one service run. Empty and populated describe the
artifact store at startup. OS file cache state was uncontrolled. On the
empty pass the first Omni request also installed verified local files.
The store grew to about 21 GiB across six models. The trace measures
end-to-end request time without isolating installation cost.

The [shared text run](text.json.gz) matched 3,072 tokens across 48 requests.
The [capacity run](capacity.json.gz) reproduced the [original outputs](../capacity/dense-before.json)
after KV page reuse. [Omni and DDPM](modal.json.gz) reproduced the
[rc9 outputs](../residency/modal.json).
