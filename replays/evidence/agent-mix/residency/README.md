# Five warm workers and one cold Omni request

On 2026-12-15, MuxRT 0.2.0-rc9 ran the [residency replay](../../../benchmarks/native_stock/residency.py)
on an RTX 5060 Ti 16 GiB. The Linux archive built with the sources through
f0ca6601 has SHA-256 `8cadc8a04c40851ec3abcb3acda043a21e4ddb5bf56bce31131e555cb046b60b`.
The [service trace](rotation.json) includes binary and worker hashes,
activation receipts, outputs, states and process-group memory readings
after each response. The [modal replay](modal.json) additionally checks
DDPM and the Omni audio, image and joint paths.

## Rotation

Five initially ready instances held 15,282 MiB in grants. They used
14,286 MiB at the last response before switching. A sixth grant of
10,012 MiB could not coexist with that set. Under the opt-in
[deployment setting](../../../../docs/deployment.md), MuxRT retired idle
Qwen3-4B and Qwen3-0.6B. Whisper, SmolLM2 and SD 1.5 remained ready.
With Omni loaded, the four workers used 13,578 MiB. At the end of the
replay the original five workers were ready again, using 14,286 MiB.

| Request | Elapsed seconds |
|---|---:|
| Initial Qwen3-4B | 1.410 |
| First Omni including the switch | 5.504 |
| Resident Omni | 0.357 |
| Returning Qwen3-4B including the switch | 7.612 |
| Returning Qwen3-0.6B | 0.849 |

All six pairs of outputs matched. The Omni prompt combined an image
and four seconds of audio. The decoded answer had to identify red and
speech. The other checks used exact generated tokens, RGB SHA-256 or
zero transcript word errors. The replay issues sequential jobs with
a populated local artifact cache. These are individual request times,
including inference, and post-response memory samples. This experiment
does not measure in-flight peak usage or active-session migration.

## Failures covered by the regression

- An observation taken during the first load could already reflect its
  allocation. Reserving the same bytes again skipped the other four
  prewarms. A post-acknowledgement sample now governs admission.
- Keeping fixed instances by default correctly denied the sixth grant.
  Enabling retirement lets the request wait for idle workers. Real grants
  stay charged through the unload acknowledgement.
- An intermediate controller chose victims using logical shortfall and
  hit a 205 MiB shortfall at the independent launch check. The scheduler
  now includes the outstanding part of each physical grant and refreshes
  the reading between retirements. The launch check remains in place.

## Reproduction

Use a fresh directory, the same model and fixture roots as the
[four-model replay](../README.md), and a cache on disk. The script writes
a separate residency deployment and accepts an existing four-model
deployment from the same archive. Use a second pass for a populated cache.
Expect different timings with cold files and different memory pressure.

```bash
T=replays/benchmarks/native_stock
python3 "$T/residency.py" "$ARCHIVE/bin/muxrt" "$MODELS" "$JFK" "$REF" "$DEPLOY" > rotation.json
python3 "$T/modal.py" "$ARCHIVE" "$MODELS/Qwen2.5-Omni-3B" "$MODELS/ddpm-cifar10-32" "$JFK" > modal.json
cargo test --locked -p contracts -p dispatch -p muxrt-host
```
