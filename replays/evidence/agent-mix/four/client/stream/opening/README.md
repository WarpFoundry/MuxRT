# Independent opening and resume widths

The [dense CUDA worker](../../../../../../../extensions/dense-cuda/decoder.cuh)
can process two causal spans together and decode four rows at once.
A four-prompt call therefore runs two sequential forward passes before
the worker can reply. The new package publishes the span capacity as the
opening limit. The dispatcher may publish the first pair and reconsider
other runnable work between those passes. Subsequent offers can still
combine all four sessions. No kernel, weight, tokenizer, precision,
sampling or speculative decoding settings changed.

## Matched four-way streams

We repeated the [streaming protocol](../README.md) using opening-preview
and fresh vLLM processes. The same 64 requests, RTX 5060 Ti, BF16 KV
and checkpoints were used in each order. The paired client timestamps
measure service delivery. The adapter and transport costs are included.
TTFT is the per-request time to first token. Prefill ends once all four
requests have a token. Decode counts tokens delivered after that point.
Early counts tokens following an individual first token but preceding
that common boundary. Both orders use the same set of prompts.

Use the commands in the parent directory with the new CLI. Pass this
directory to the [auditor](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/check_client_burst.py)
to check the saved timings, answers and engine identities against the
local checkpoints.

| Precision | First service | Service | Prefill | Decode | Delivered | TTFT mean / P95 ms | Early | Score |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | MuxRT | MuxRT | 6109.54 | 193.66 | 166.38 | 173.77 / 282.50 | 0 | 56 |
| BF16 | MuxRT | vLLM | 5799.72 | 187.46 | 160.64 | 245.06 / 298.02 | 2 | 54 |
| BF16 | vLLM | MuxRT | 6088.28 | 193.60 | 166.26 | 174.31 / 283.69 | 0 | 56 |
| BF16 | vLLM | vLLM | 5724.88 | 186.37 | 160.30 | 201.65 / 300.93 | 25 | 54 |
| NVFP4 | MuxRT | MuxRT | 24745.18 | 484.08 | 442.01 | 43.02 / 70.34 | 0 | 31 |
| NVFP4 | MuxRT | vLLM | 21283.37 | 463.75 | 420.76 | 55.48 / 81.43 | 23 | 31 |
| NVFP4 | vLLM | MuxRT | 24776.17 | 482.96 | 441.15 | 43.00 / 70.32 | 0 | 31 |
| NVFP4 | vLLM | vLLM | 20959.77 | 463.81 | 420.36 | 55.91 / 80.24 | 26 | 31 |

The previous MuxRT package and this one returned identical 16,384
token IDs across the four runs. BF16 mean TTFT fell by 26.52% and
26.66%. NVFP4 mean TTFT fell by 26.00% and 25.57%. The first pair can
now receive results earlier. There was no comparable reduction in P95.
Relative to the previous MuxRT package, delivered throughput changed
by less than 1% in each run. Relative to vLLM, MuxRT retained every
correct answer, adding lookup/3 and sort/2 in BF16. Previous NVFP4
retention failures on other input schedules remain open.

## Same-binary control

On Qwen3-0.6B BF16 the [control](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/opening_width.py)
imports once and changes only the resolved opening limit. The legacy
case omits the optional field. Each process warms one group and
measures eight groups of four rotating prompt positions, with seed
410717 and 16 output tokens each. This tests reuse across model
sizes within one family. It does not measure task accuracy.

```sh
python "$T/opening_width.py" "$CLI" "$SMALL" "$out/control.json"
```

| Opening limit | Mean TTFT ms | Mean batch completion ms |
| ---: | ---: | ---: |
| 4 | 37.100 | 100.389 |
| 2 | 28.503 | 100.313 |
| 2 | 28.494 | 99.765 |
| 4 | 37.009 | 99.636 |

The four runs returned identical sequences across all 32 prompts.
The [installed package test](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/extensions/dense-cuda/tests/four.py)
also covered all three checkpoints, separate submissions and grouped
submissions, with decode widths shrinking from four through one.
