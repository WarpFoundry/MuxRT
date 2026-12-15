# Two simultaneous Qwen3-4B requests

On a single RTX 5060 Ti, both engines ran the same 16 prompts in eight
consecutive pairs, 2,289 input tokens per trial. The reference used vLLM
0.35.0 in process so both requests were queued before the first step.
MuxRT 0.2.0-rc33 accepted each pair as one stdin array. Each process ran
a warmup pair, then three trials. The same native worker served both
precisions. Files, GPU identity, input IDs and vLLM settings are bound to
the [single-request evidence](../vector-decode/README.md).

| Precision | Engine | Prefill tok/s | Decode tok/s | Client output tok/s |
|---|---|---:|---:|---:|
| BF16 | vLLM | 5425.30 | 96.39 | 94.11 |
| BF16 | MuxRT | 5454.35 | 96.75 | 94.42 |
| Local NVFP4 | vLLM | 15039.65 | 229.41 | 225.12 |
| Local NVFP4 | MuxRT | 16308.18 | 234.14 | 229.69 |

For each trial, sum the eight intervals from pair admission to the
later first token. Divide total input tokens by this sum for prefill.
Decode counts 1,008 subsequent tokens over the sum of intervals from
the later first token to the later final token. Client throughput
counts all 1,024 outputs over elapsed pipe round trips. Report medians
across trials. MuxRT uses host step completion times. vLLM uses engine
step returns. Native widths come from dispatch receipts. External widths
count requests emitting tokens in each step. All 64 steps per pair had
width two. All 16 continuations matched token for token at each precision
in every trial.

Both used greedy decoding with EOS ignored, 64 output tokens, 16-token
pages, a 1,024-token context, BF16 KV and two sessions. No speculative
decoding, prefix caching or pruning. NVFP4 uses the same locally prepared
compressed-tensors checkpoint on both sides. Quantization can change
accuracy relative to BF16. This run only tests parity within a precision.

The observed BF16 differences (+0.54% prefill, +0.37% decode) are small.
Three warm trials in a single process per configuration cannot establish
a stable advantage across restarts or machines. Local NVFP4 differences
were +8.43% prefill and +2.06% decode. These measurements cover just one
GPU, model and arrival pattern.

## Single-session checks and packaging

For each precision the rc33 worker ran eight single-session choice panels
and 32 single-session 64-token tasks. The comparator checks them against
the previously verified responses. The 3,072 choice prompts include
two formats of 1,536 questions. Token parity preserves the following
scores from the linked baseline across engines.

| Checkpoint | Plain choice | Answer prefix | Short answers |
|---|---:|---:|---:|
| BF16 | 568/1536 | 672/1536 | 28/32 |
| Local NVFP4 | 527/1536 | 627/1536 | 24/32 |

The additional single-session timing run
uses two trials against the archived vLLM phase results. All 16 timed
continuations matched at both precisions.

| Precision | Engine | Prefill tok/s | Decode tok/s |
|---|---|---:|---:|
| BF16 | Archived vLLM | 4200.88 | 48.63 |
| BF16 | MuxRT | 4535.81 | 49.40 |
| Local NVFP4 | Archived vLLM | 9780.11 | 115.64 |
| Local NVFP4 | MuxRT | 11298.49 | 117.76 |

Local release archive SHA-256
`b1b040f9efe2f76328d615390099b596f8e74ac52cdded72799a5e88db5c7f75`.
The CLI and worker matched their measured binaries after stripping debug
information. Both chat runs returned 5 for 2 + 3. Release smoke tests
ran without LD_LIBRARY_PATH. CUDA 13 libraries were available during
inference. No model weights are bundled.

## Reproduction

Use the build from commit `987b119b` and the benchmark scripts associated with
this evidence. Set BIN to the native-chat CLI with its unstripped worker,
MODEL to the shared checkpoint, OUT to an empty directory and VLLM to the
reference Python executable. Use bf16 or nvfp4 for MODE. The archived
single-request quality and sequence panels use the commands in the
linked single-request record. The checker also compares the new worker's
single-session responses to that validated archive.

```bash
T=replays/benchmarks/native_stock
python "$T/phase_bench.py" vllm "$VLLM" "$MODEL" "$OUT/$MODE-vllm-group.json" \
  --pairs --audit-config --repeats 3 --vllm-block-size 16 --vllm-dtype bfloat16 \
  --vllm-kv-mib 288 --vllm-bf16-reduction observe
python "$T/phase_bench.py" native "$BIN" "$MODEL" "$OUT/$MODE-native-group.json" \
  --pairs --audit-config --repeats 3
python "$T/check_grouped_phases.py" replays/evidence/agent-mix/grouped-phases --require-gains
python "$T/test_grouped_phases.py"
```
