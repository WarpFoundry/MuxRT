# Shared prefill storage on RTX 5060 Ti

2026-12-22, MuxRT 510bd98e and AxonMill 177379b. BF16, one request.
Each latency cell gives median first token / next 15 tokens in milliseconds.
Each length pools eight warm samples per importer. Reservation and measured
peak are separate values in MiB.

| Model | Plan | Reserved | Peak | 16 | 128 | 512 |
|---|---|---:|---:|---:|---:|---:|
| SmolLM2-135M-Instruct | native | 705 | 546 | 2.181 / 22.419 | 2.500 / 22.732 | 6.777 / 25.283 |
| | packed | 781 | 622 | 2.037 / 22.233 | 2.264 / 22.642 | 5.699 / 25.120 |
| | shared | 707 | 558 | 2.192 / 22.261 | 2.508 / 22.589 | 6.033 / 25.203 |
| Qwen3-0.6B | native | 1586 | 1474 | 4.593 / 55.747 | 7.344 / 56.274 | 18.515 / 59.937 |
| | packed | 1922 | 1838 | 4.063 / 55.657 | 5.865 / 56.363 | 17.045 / 59.978 |
| | shared | 1592 | 1486 | 4.736 / 55.766 | 6.654 / 56.308 | 18.108 / 60.000 |

Export each checkpoint at capacity 640. Build ONNX with PT2 as peer using
`decoder-v1 --prefill-rows 512 --stream-turns 16 --compact-diagnostics --pair-projections --parallel-linear --fuse-residual-rms --fuse-rms-rotary`.
Omit the provider for native. Use `--linear-provider cublas-prefill-packed`
or `--linear-provider cublas-prefill-shared` for the other plans.
Run [replay.py](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/graph-checkpoint/phase-layouts/replay.py) with host, checkpoint, output
prefix, JSON path and `native packed shared`. PT2 reverses the ONNX order.
All six runs per checkpoint agree on every generated ID across 24 prompts.
The compressed files contain samples. Pair manifests identify shared builds.

For [quality.py](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/graph-checkpoint/phase-layouts/quality.py), point each body directory
at its shared build. Both importers agree across 384 questions.
Against archived auto-tune-suite answers, SmolLM2 scored 44 versus
43 for vLLM and 44 for SGLang, losing 0 and 1 peer-correct answers.
Qwen scored 86 versus 87 and 87, losing 2 and 1. Neither external engine
was rerun here. Shared storage remains optional given the higher peak
versus native, short-input regressions and unresolved quality losses.
