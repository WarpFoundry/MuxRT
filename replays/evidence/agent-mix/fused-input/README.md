# Fused W8 input and final-layer work

The rc21 Linux tarball built with the changes through 2fa3a2e9 has SHA-256
`6ebbb914b1ad9e4c62796964f9c69f4bc41c921bf9a140eaaa8b0a66064a265f`.
The [card](../tiles/device.txt), [W8 artifact and panels](../channel/README.md)
and [phase definitions](../tiles/README.md) are unchanged.

## Two arithmetic paths

The release uses FP32 KV storage and corrects W8 projection inputs.
It combines gate and up projections with SwiGLU and writes the two BF16
terms directly for down projection. After the final layer fills KV, a
single sequence needs only the last output row. Keeping the last 32
rows preserves tensor arithmetic. Joint turns retain all rows.

The separate fast worker applies the same ideas to the
[corrected attention experiment](../precision/README.md) using the
rc20 CLI. It has BF16 KV and one BF16 term for W8 input activations.
It still uses FP32 residuals and other intermediates. The CLI archive
does not include this worker. Compared with its own arithmetic control
the checker requires every one of 768 first-token predictions and all
16 complete continuations to match for each worker.

The three-pass phase trace put the release at 58.37 ms, 2,451 prompt
tokens/s and 86.05 decode tokens/s. The [rc20 control](../occupancy/README.md)
measured 60.06 ms, 2,382 and 85.53 respectively. The two 384-question
prediction vectors matched rc20 exactly. The boundary replay used 16
lengths from 16 to 1,008 tokens. Both serial and queued rc21 runs matched
every eight-token rc20 continuation. Six queued requests shared at least
one prefill step with another request.

## Paired measurements

The fast worker and vLLM 0.35.0 each ran in two fresh processes, ordered
vLLM, fast, fast, vLLM. Each had two passes through the same 16 prompts,
one active request and 2,048 KV slots with no prefix reuse. Both lengths
were warmed. A prompt generated one and 64 tokens in separate requests,
alternating their order by prompt and pass. The same client timer spans
JSON serialization through response parsing. First-token time includes
sampling and transport. Divide total input tokens by total one-token
time for prompt throughput. Subtract summed one-token time from summed
64-token time and divide 1,008 by that difference for estimated decode
tokens/s. This indirect estimate includes host overhead and cannot
establish a strict device-level decode advantage. Small differences
and different internal arithmetic warrant further testing.

| Four-pass median | First ms | Prompt tokens/s | Estimated decode tokens/s | Wall output tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Fast experiment | 33.01 | 4333.51 | 85.54 | 83.17 |
| vLLM | 34.30 | 4171.40 | 84.98 | 82.51 |

In a separate three-pass trace, the fast worker measured 84.97 decode
tokens/s, essentially tied with the [older vLLM step data](../tiles/README.md).
The paired timing lead does not resolve that difference. The fast worker
scored 135 plain and 167 prefixed. The stronger per-panel references
scored 136 and 168. The release scored 135 and 168.

## Reproduction

Use the [panel preparation](../channel/README.md), set BIN20 and BIN21
to the absolute paths to the extracted CLIs and set VLLM and W8 as in
the original comparison. Run `bash replays/evidence/agent-mix/fused-input/replay.sh`
from the repository root. The script builds only the experimental dense
worker in a temporary tree and saves the fresh evidence in the current directory.

Audit the archived [summary](summary.json) with
`python3 replays/benchmarks/native_stock/check_fused_input.py replays/evidence/agent-mix/fused-input`.
