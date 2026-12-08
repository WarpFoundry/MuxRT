# Six whole-package panels on one service build

All 388 input sequences and all generated tokens matched the frozen service references. The executable SHA-256 was `2296259e34f24757585d6dfc64c09e28fbd28a9cfb02f005dad8de69ba303a8e`. All six panels used a single RTX 5060 Ti, batch one, worker CPUs 0–7 and four warm-up requests per start. The 0.8B long package used the width-three MTP 24-round / 192 ms profile. The 4B long XPress package used the 12-round declaration. The short profiles and the 8B long profile retained their frozen settings. Runs were serial in the order 0.8B long, 4B long, 8B long, 0.8B short, 4B short, 8B short. Each panel had one timed service start.

| Panel | Exact requests | Decode tok/s | Whole-request tok/s | Decode margin against highest matched trial | Request margin against highest matched trial |
|---|---:|---:|---:|---:|---:|
| 0.8B long | 128 | 341.596 | 327.623 | −0.301 | −0.526 |
| 0.8B short | 48 | 347.777 | 314.865 | −0.122 | +0.165 |
| 4B long | 64 | 117.689 | 113.101 | −0.054 | −0.053 |
| 4B short | 42 | 241.673 | 212.580 | +0.093 | +0.057 |
| 8B long | 64 | 106.621 | 94.763 | −0.004 | −0.012 |
| 8B short | 42 | 210.664 | 182.929 | −0.051 | −0.075 |

Seven of twelve metrics reached the maxima from the frozen reference and the four complete earlier suite archives. Three reached the stricter maxima when the independent long-profile trials were included. The largest deficit was 0.526 tok/s on 0.8B long whole requests. Historical maxima select a single measured value per metric and include between-start variation. Both gates apply the exact numerical requirement with no tolerance. [Complete-suite comparison](previous-suite.json) · [Comparison including single-panel highs](all-matched.json)

Run the stricter check from the repository root using Bash. The current data returns exit status 1.

```bash
suite=replays/evidence/stage-composition/whole-release
args=(--runs "$suite/combined-profiles" --prior-runs "$suite" "$suite/frame-replay" "$suite/session-slots" "$suite/grant-admission")
for trace in "$suite/solo-08b-long.jsonl.gz" "$suite"/long-turns/long-*.jsonl.gz; do
    args+=(--prior-panel 08b-long "$trace")
done
for trace in "$suite"/xpress-turns/*.jsonl.gz; do
    args+=(--prior-panel 4b-long "$trace")
done
python3 -m replays.benchmarks.stage_composition.whole_release_report "${args[@]}" --require-highs
```
