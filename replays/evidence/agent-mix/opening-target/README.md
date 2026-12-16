# First output budget experiment

On an RTX 5060 Ti, each BF16 deployment kept its base layout. A uses
the package limit of 128 input tokens. B uses the calibrated limit.
Each trial replays four simultaneous requests of each length 8, 32,
64, 96 and 128 with four generated tokens. Calibration and replay use
different final input IDs. The test checks identical output IDs across
all replay passes and verifies initial widths of four or two.

Each cell sums five length-specific medians in microseconds. Excess is
the sum of per-request waits above the target within a batch. Completion
runs from earliest acceptance to last finish. The trials ran in ABBA
order with one warmup and five measured passes per length.

| Model | Target | B limit | Metric | A | B | B | A |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 6000 | 64 | Excess | 53633 | 42352 | 41920 | 53702 |
| | | | Completion | 103036 | 107038 | 105960 | 102003 |
| SmolLM2-1.7B-Instruct | 13000 | 32 | Excess | 200292 | 133087 | 129537 | 201596 |
| | | | Completion | 249374 | 255396 | 250605 | 248139 |

These exploratory budgets expose a tradeoff. Both models took longer
to finish. The synthetic inputs cannot establish accuracy, prefill or
decode gains against an external engine, or behavior under mixed traffic.

Run from the repository root with a native CLI and installed CUDA workers.

```sh
python tests/plugins/native_opening_target.py "$cli" "$models/Qwen3-0.6B" 6000 qwen.json
python tests/plugins/native_opening_target.py "$cli" "$models/SmolLM2-1.7B-Instruct" 13000 smol.json
```

## Base-only calibration

The test removed all optional resident layout offers from temporary
package manifests before tuning. The same host measured and applied an
opening policy on three BF16 models without increasing the declared
resident MiB. The chosen widths and generated IDs were checked during
replay. The target is an exploratory per-request budget. The columns
below average all 200 request waits and 50 batch completions per arm
in milliseconds, including requests finishing inside the budget.
The left number uses the package limit of 128 and the right uses the
measured limit. Each arm includes two trials.

| Model | Target ms | Limit | Mean first output ms | Mean batch completion ms |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 6 | 64 | 8.34 → 7.70 | 20.51 → 21.25 |
| Qwen3-4B | 32 | 32 | 47.94 → 42.16 | 110.11 → 115.00 |
| SmolLM2-1.7B-Instruct | 13 | 32 | 22.30 → 18.36 | 49.88 → 50.24 |

These results show lower average first-output waits at a cost to batch
completion time. None of the mean waits meets the stated target.

```sh
test_path=tests/plugins/native_opening_target.py
python "$test_path" "$cli" "$models/Qwen3-0.6B" 6000 small.json --base-only
python "$test_path" "$cli" "$models/Qwen3-4B" 32000 large.json --base-only
python "$test_path" "$cli" "$models/SmolLM2-1.7B-Instruct" 13000 smol.json --base-only
```
