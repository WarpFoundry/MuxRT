# Equal relative weight for two output phases

The host from 4426ccea used the same stock CUDA worker, hardware, pool
limits, BF16 checkpoints and request protocol as the
[completion-time calibration](../automatic-views/README.md).
Each four-way deployment was calibrated on a separate seed with
`compare_profiles` and one batch marked `balance_phases`. The independent
medians use the last first output in the batch and the interval from
there to the last completion. These include service costs. The holdout
input rates below use isolated one-token requests.

Both deployments selected the resident profile. The Qwen3 row-cache-28
score was 236773 against 239962 for the 840 MiB alternative. The SmolLM2
base scored 613266 against 622816 for the 1352 MiB alternative. Smaller
scores win. Scores are relative phase durations scaled to the base
completion time. Both choices differ from the fastest total time in
their own calibration reports.

| Model | First service | Input tok/s native / SGLang | Gain | Decode tok/s native / SGLang | Gain | Peak MiB native / SGLang |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | SGLang | 29487.65 / 14591.41 | 102.09% | 1247.19 / 1080.43 | 15.43% | 2542 / 2884 |
| Qwen3-0.6B | MuxRT | 30505.36 / 14028.06 | 117.46% | 1228.75 / 1079.96 | 13.78% | 2542 / 2884 |
| SmolLM2-1.7B-Instruct | SGLang | 11737.62 / 9119.62 | 28.71% | 426.79 / 449.18 | −4.98% | 4462 / 5328 |
| SmolLM2-1.7B-Instruct | MuxRT | 11910.33 / 9140.44 | 30.30% | 429.05 / 449.32 | −4.51% | 4462 / 5328 |

Neither model passed both orders. SmolLM2 gave up the decode gain of
single-copy storage. This ranking remains optional. The native outputs
matched the previous native run token for token. Both engines solved
the same 17/32 and 21/32 tasks respectively. Before EOS, Qwen3 outputs
agreed across engines. SmolLM2 differed on two requests with SGLang
first and one in reverse order. This small panel cannot establish
general quality parity.

Follow the [replay instructions](../automatic-views/README.md#reproduction)
with a new output directory, adding `--balance-phases` to the
`profile_layouts.py` invocation. The helper independently checks the
score of the resolved layout. Each directory contains the raw tuning
report and four client traces. The final checker exits with status 1
for each archived comparison because the decode target was missed.
