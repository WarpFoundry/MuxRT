# Same-checkpoint Qwen3-4B W8 comparison

The Linux rc16 archive built from e3759fb5 has SHA-256
`7d4f5233e76edbeea4afae87e9f1ff465b7161a38aa4357d1f2ae3853e3a2646`.
The [CUDA plugin](../../../../extensions/dense-cuda/README.md#compressed-tensors-channel-w8)
and vLLM 0.35.0 loaded identical SafeTensors shards, tokenizer and
configuration. The external fixture kept the [rc15](../w8/README.md)
signed codes, added a bias of 128 to each byte and stored four bytes per
little-endian I32. Row scales were rounded to BF16 once for both engines.
Both use the same W8 weights. MuxRT keeps FP32 activations and a corrected
BF16 Tensor Core prefill, while vLLM runs with bfloat16. Their arithmetic
and KV storage types differ.

## Measurement

One RTX 5060 Ti 16 GiB, 1,024 tokens per session, two sessions of KV
capacity, no prefix reuse and one outstanding request. vLLM reported
2,048 GPU KV tokens at 288 MiB. Runs used separate processes and the
same JSON lines transport, token IDs and greedy decoding. The benchmark
warms the first input then times three consecutive passes of 16 fixed
prompts and 64 output tokens per prompt. The median pass includes
prompt processing. NVML samples sum GPU process memory at response
boundaries. They do not measure startup or transient peaks.

A separate pass times a single-token generation on each of those same
16 prompts, followed by the 64-token panel. The first token must match.
Subtracting the mean one-token time from the full mean and dividing
by 63 estimates subsequent token cost. This includes service overhead
and uses independent requests. Direct measurement would require a
streaming trace or a kernel profile.

| Same W8 files | Median tok/s | Mean 1 token | Mean 64 tokens | Estimated subsequent ms/token | Sampled MiB |
|---|---:|---:|---:|---:|---:|
| MuxRT | 67.88 | 166.52 ms | 939.92 ms | 12.28 | 5124 |
| vLLM | 82.42 | 33.79 ms | 775.80 ms | 11.78 | 4922 |

MuxRT reached 82.36% of vLLM's throughput, below the 95% target.
The one-token difference accounts for about 81% of the total latency
difference. Prioritize prefill. Each engine ran its three throughput
passes in a single session, so these are within-session repetitions.

## Quality

The local MMLU-Pro subset contains 64 questions per subject for business,
economics, history, math, philosophy and psychology. The panel builder
orders by a hash of the source question ID within each subject and skips
inputs over 1,023 tokens. Only the first generated token counts. Invalid
options count as errors. The initial instruction requested only a letter.
Frequent explanatory responses motivated a second pass on the same IDs
with `The correct answer is (` prefilled at the assistant boundary.

| Engine | Plain correct | Plain invalid | Prefilled correct | Prefilled invalid |
|---|---:|---:|---:|---:|
| MuxRT BF16 | 136 | 113 | 168 | 0 |
| MuxRT W8 | 135 | 123 | 168 | 0 |
| vLLM W8 | 136 | 121 | 167 | 0 |

The prefixed MuxRT W8 answers matched BF16 on 364/384 items and vLLM
W8 on 378/384. Equal aggregate scores can mask changes on individual
questions. This subset and prompt format have limited coverage. The
test does not establish general quality equivalence or a full MMLU-Pro
score. The CPU FP64 oracle separately verifies short greedy continuations
against the same packed values.
## Reproduction

Use Qwen3-4B directories containing either BF16 or the packed W8 artifact
under different roots. Set `BIN` to the rc16 executable, `VLLM` to the
vLLM Python executable and `DATA` to the local TIGER-Lab/MMLU-Pro test
Parquet (SHA-256 `0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8`).
The dataset metadata reports revision `b189ec765aa7ed75c8acfea42df31fdae71f97be`.
The panel builder needs PyArrow and tokenizers. Only labels, IDs, input
digests and model responses are archived.

```bash
T=replays/benchmarks/native_stock
profile=extensions/dense-cuda/qk-norm/plugin.json
python3 "$T/channel_panel.py" "$DATA" "$W8" "$profile" --plain > panel.json
python3 "$T/channel_panel.py" "$DATA" "$W8" "$profile" > prefix.json
PYTHONPATH="$T" python3 - <<'PY' > labels.json
from pathlib import Path
from channel_panel import labels
import json
print(json.dumps(labels(Path("panel.json"), Path("prefix.json"))))
PY
python3 "$T/channel_bench.py" vllm "$VLLM" "$W8" panel.json vllm.json
python3 "$T/channel_bench.py" native "$BIN" "$BF16" panel.json bf16.json --repeats 1
python3 "$T/channel_bench.py" native "$BIN" "$W8" panel.json native.json
python3 "$T/channel_bench.py" native "$BIN" "$W8" prefix.json native-prefix.json --split --repeats 1
python3 "$T/channel_bench.py" vllm "$VLLM" "$W8" prefix.json vllm-prefix.json --split --repeats 1
python3 "$T/channel_bench.py" native "$BIN" "$BF16" prefix.json bf16-prefix.json --split --repeats 1
gzip -nc "$W8/config.json" > config.json.gz
gzip -n labels.json {bf16,native,vllm}{,-prefix}.json
python3 "$T/check_channel.py" .
```

Audit the [summary](summary.json) on CPU with
`python3 replays/benchmarks/native_stock/check_channel.py replays/evidence/agent-mix/channel`.
