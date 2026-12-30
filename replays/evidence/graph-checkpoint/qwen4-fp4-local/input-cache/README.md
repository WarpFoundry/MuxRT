# Host input tables on RTX 5060 Ti

The optional AxonMill `--cache-inputs` plan keeps token embeddings,
packed n-gram weights and block scales in CPU memory for the worker's
lifetime. It adds 12,537,376,768 bytes, rounded up to 11,957 MiB in the
host grant. MuxRT checks this against the indexed tensors on import and
again before loading. Requests read original bytes from immutable memory
and avoid starting file readers. The default still reads rows on demand.
This option has a substantial startup and host memory cost.

## Same binary, two plans

Each column below pools ten measured requests per length and plan.
The baseline is [expert preloading](../dynamic-preload/preload.json).
The [new plan](inputs.json) changes only the input cache and CPU grant.
Both retain the original Qwen4 FP4 shards, FP8 KV, BF16 expert inputs,
512-token chunks and a 14,848 MiB device budget. No prefix or draft reuse.

| Input tokens | Device prefill ms, base / cached | TTFT ms, base / cached | Decode tokens/s, base / cached | Lower TTFT |
|---:|---:|---:|---:|---:|
| 16 | 71.88 / 58.84 | 72.29 / 59.23 | 66.39 / 74.36 | 10/10 |
| 128 | 247.10 / 231.75 | 247.47 / 232.29 | 63.77 / 69.58 | 9/10 |
| 512 | 787.24 / 727.27 | 787.81 / 727.86 | 64.97 / 68.50 | 10/10 |

The first baseline saw much higher I/O stalls than the second. The
second baseline nearly matched the cached decode rates. Each rate
below is the median over five requests of 15 decode intervals each.
Startup includes the first warmup until first token. It excludes import.
The kernel file cache was left intact between processes.

| Launch | Startup s | Sampled peak anonymous MiB | 512-token median disk MiB | Decode tokens/s at 16 / 128 / 512 |
|---|---:|---:|---:|---:|
| base1 | 63.18 | 6,730 | 57.28 | 59.87 / 62.35 / 48.49 |
| inputs1 | 65.84 | 18,704 | 0 | 74.31 / 69.55 / 68.41 |
| inputs2 | 37.84 | 18,687 | 0 | 74.40 / 69.67 / 68.59 |
| base2 | 25.58 | 6,731 | 57.30 | 72.75 / 69.69 / 67.96 |

All four runs reported zero sampled scope swap. These results compare
MuxRT configurations only. The [independent reference](../gb206-replay/)
has unresolved answer, repeatability and precision differences. Its
historical timings were collected separately with different placement.

## Reproduction

Generate the plan in AxonMill with `--device-mib 14848 --host-mib 19340
--fit-prompt 512 --placement min-host --fixed-order first-route
--preload-experts --kv-dtype float8_e4m3fn --cache-inputs`.
Use the mixed-moe build script with each plan. Run its `check-plan.sh`
with the plugin directory and model root. Import using context 2048 and
one session. Launch the [native probe](../../../../benchmarks/decoder_panel/q4-speed/)
in the order above with two warmups per length per round.

```sh
systemd-run --user --scope --quiet -p MemoryMax=20G -p MemorySwapMax=512M \
    env MUXRT_PROBE_SCOPE=1 "$CLIENT" probe-muxrt 5 "$HOST" "$DEPLOYMENT"
```

The client records pressure counters alongside timings. Public logs
replace GPU UUIDs with zeros. Run `bash check.sh` here to regenerate
summaries, check all 180 requests against the previous worker's IDs
and log probabilities and validate the recorded resume and panel results.
For live checks use [scored resume](../../../../benchmarks/decoder_panel/check-resume.sh)
with `--scores` and the [full panel](../native-fp4/panel.sh) with the
installed plugin. The score digest covers all 384 development prompts.
The ordered top IDs cover both sets of 384 prompts.
