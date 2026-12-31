# Recurrent gain precision trial

Keep the current engine. Retaining the sigmoid result in FP32 in both recurrence paths reduced development accuracy and increased the number of correct Flare answers lost. The input to sigmoid still rounds to BF16. The [trial patch](trial.patch.gz) only applies to a disposable build. Weights and scales stay unchanged.

| Check | Current uniform worker | Trial |
|---|---:|---:|
| Equal input prefixes, recurrent relative L2 | 0.002811 | 0.002885 |
| Last row, first residual relative L2 | 0.013148 | 0.011363 |
| Synthetic first winners matching Flare | 6/7 | 5/7 |
| Development correct | 247/384 | 241/384 |
| Lost from the first / second Flare run | 15 / 12 | 16 / 13 |
| Distinct correct answers lost | 19 | 21 |

The first five captured arrays match the [control report](../first-path/report.json) in all statistics. A smaller residual error alone would have selected the weaker worker. The [zero-state check](../first-path/#zero-state-check) suggests testing the order of operations across a whole causal block.

All 42 histories passed full-vocabulary recomputation. Ten of 15 measured synthetic continuations changed. The timing entries compare separate direct runs with the [archived control](../mapped-promotion/). They cannot establish service parity. No holdout was opened.

## Replay

Run from this directory with CUDA_HOME set, the frozen layout and the development panel.

```sh
bash check.sh
bash replay.sh MODEL LAYOUT DEVELOPMENT.json NEW_OUTPUT_DIR
bash ../graph-match/capture.sh --trial trial.patch.gz MODEL LAYOUT CORE FLARE_SOURCE FLARE PUBLISHER TRUST NEW_TRACE_DIR
```

The [stream scorer](score.sh) expects the 45 timing requests, 42 histories and 384 questions in that order. It validates the full stream and reports retention independently from aggregate accuracy. Compare candidate.json, candidate.jsonl and candidate.sha256 from the trace directory with this archive. The recorded trial used a fresh two-pass Flare capture matched to the previously verified raw digests and top-five results. The combined script also reruns stock Flare and the native control.
