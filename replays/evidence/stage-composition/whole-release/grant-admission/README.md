# Generation with fixed-grant routing

The service from 9010bd2 ran six batch-one panels serially on the RTX 5060 Ti with CPU affinity 0–7. Short and long panels capped output at 64 and 256 tokens. Each start replayed four unmeasured warm-ups before the frozen requests. The 0.8B long deployment retained its width-three MTP profile, 12-round limit, 96 ms slice and original stop ID. The 4B panels used XPress, and 8B FP8 used its respective masked or tree profile. Cooperative arrival hints were enabled for the long panel sequence. All 388 requests matched their frozen input and output tokens.

| Panel | Exact requests | Prior decode high | Current decode | Prior request high | Current request |
| --- | ---: | ---: | ---: | ---: | ---: |
| 08b-long | 128 | 340.93 | 340.49 | 327.11 | 326.26 |
| 08b-short | 48 | 347.50 | 347.90 | 314.58 | 314.70 |
| 4b-long | 64 | 117.32 | 117.32 | 112.77 | 112.76 |
| 4b-short | 42 | 241.47 | 241.58 | 212.34 | 212.52 |
| 8b-long | 64 | 106.60 | 106.63 | 94.73 | 94.78 |
| 8b-short | 42 | 210.65 | 210.71 | 182.91 | 183.00 |

Both rates count tokens per second. The comparison takes the highest observation for each metric across the frozen reference, first whole-release replay, framing replay and session-slot replay. The archived solo 0.8B long run was below the session-slot high on both measures. The reported deltas measure this hardware run; the paired prompt intervals describe the comparison against the frozen control. There was one process start per panel, so cross-start variance remains unmeasured here.

The strict historical check recorded 4 of 12 rates below their previous maxima. Each metric's source and signed margin appear in the [report](summary.json). Recheck the raw traces from the repository root with this command. The process returns status 1 when a throughput metric falls below its recorded high.

```sh
suite=replays/evidence/stage-composition/whole-release
python3 -m replays.benchmarks.stage_composition.whole_release_report \
  --runs "$suite/grant-admission" \
  --prior-runs "$suite" "$suite/frame-replay" "$suite/session-slots" --require-highs
```
