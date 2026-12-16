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
