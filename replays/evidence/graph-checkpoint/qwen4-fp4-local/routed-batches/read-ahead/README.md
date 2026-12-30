# Cold expert read-ahead on RTX 5060 Ti

A W4A16 [device trace](device.json) of the unchanged worker in 89a4fcd6
showed 676 ms of uncovered GPU time directly before 494 expert uploads
during 512-token prefill. For 128 tokens, one such gap alone was 454 ms.
The trace identifies when work resumed. It cannot identify why the host
waited. The [gap table](gaps.tsv) records prompt length, next operation,
gap count, total ns and longest gap in ns. Copy keys are direction and
byte count. Direction 1 means host to device. Run `bash gaps.sh device.json
worker.tsv` with the corresponding [GPU capture](../../../../../benchmarks/decoder_panel/q4-speed/)
to regenerate the table.

The [trial](trial.patch.gz) issued POSIX_FADV_WILLNEED for up to eight
selected cold experts ahead of their checked reads. It bypassed single-row
decode and experts with device or host copies. The [native test](native.json)
checked that hints did not allocate slots or modify cache hit counters.

| Run | 16 tokens | 128 tokens | 512 tokens |
|---|---:|---:|---:|
| h1, hint | 167.19 / 45.33 | 775.76 / 48.24 | 2546.49 / 40.62 |
| b1, control | 186.28 / 54.53 | 707.98 / 52.40 | 2429.64 / 43.93 |
| b2, control | 186.63 / 49.45 | 731.36 / 53.61 | 2497.87 / 43.32 |
| h2, hint | 163.92 / 50.78 | 717.07 / 48.22 | 2411.25 / 45.48 |

Cells show median TTFT in ms and subsequent tokens/s in launch order.
Only the shortest TTFT consistently improved. Keep the worker unchanged.
All 2,880 IDs and scores matched the archived grouped run. No Flare
comparison is implied.

Run `bash check.sh` here to reproduce the reports. For a fresh run, use
[the same service procedure](../) with a16.json and separate installs.
Apply the decompressed patch to a separate checkout of 89a4fcd6 for h1
and h2 only. Use the same q4-speed binary and five rounds per launch.
