# Reusing BF16 prefill measurements on restart

Host and device code from bf0c0e55, RTX 5060 Ti 16 GB, CUDA 13 with
CUTLASS and FlashInfer headers. The installed dense descriptors opt into
`bf16_prefill_cache` and set `bf16_prefill_probe_tokens` to 96.
The default deployment is unchanged.

Run [the restart replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/bf16_view_restart.py)
twice per checkpoint with the installed native-chat CLI path, original
checkpoint directory, output JSON path and `--budget-mib` from the table.
Each pass imports into a private directory and starts 14 sequential services
with four session slots. The first warms the filesystem, GPU driver and
ordinary kernel tables. Eight timed fresh processes follow in the order
miss, hit, hit, miss, miss, hit, hit, miss. Only the site timing record
is removed for a miss. The final five starts test truncation and repair,
a reduced grant twice and restoration of the original budget.

## Median worker load time

Eight observations per condition per checkpoint across two passes.
The timer is the host's `lifecycle.last_load_ms`. It excludes import and
resolution. The reduction compares reusing measurements with measuring
again. It does not measure token throughput or time to first token.

| Checkpoint | Budget MiB | View grant MiB | Miss ms | Hit ms | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 2068 | 132 → 120 | 948.47 | 840.99 | 107.47 (11.33%) |
| SmolLM2-1.7B-Instruct | 4600 | 608 → 576 | 1681.90 | 1555.22 | 126.67 (7.53%) |

All 56 service starts completed without retries or a delay between
processes. Every hit reproduced the corresponding saved site measurements
and placement. A truncated file triggered fresh measurements. A smaller
grant missed once and then hit, and returning to the old grant reused its
previous placement. All runs of each checkpoint returned the same eight
token IDs for one synthetic input. This checks restart consistency only.
The [previous serving comparison](../measured-views/README.md) remains
separate. The two-order BF16 throughput requirement remains open.

The gzip records retain the eight timed samples and the first repair and
reduced-grant samples per pass. The warmup and three verification hits
are checked by the replay and omitted from the files.
