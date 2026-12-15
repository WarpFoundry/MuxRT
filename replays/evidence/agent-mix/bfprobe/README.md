# Selective BF16 weights on RTX 5060 Ti

The [dense CUDA plugin](../../../../extensions/dense-cuda/README.md)
through 51c037aa reads compressed-tensors W8 checkpoints with explicit
BF16 projection exceptions. The Linux rc23 tarball used here has SHA-256
`f96b8cea444742da6e437dd008560493f8f5e284837d4b40f17d58aa1741709c`.
It keeps FP32 KV and corrected activation inputs. The experimental
worker uses the [FP16 projection and KV patches](../half/README.md)
and the rc20 CLI with the mixed loader. BF16 exceptions use native
BF16 kernels. The experimental worker is excluded from the release.

## Two same-file comparisons

All phase runs use Qwen3-4B, 16 fixed prompts, 64 greedy tokens each,
a single active request, two 1,024-token slots and no prefix caching.
Medians cover three passes. vLLM 0.35.0 uses BF16 on the source model
and FP16 on the mixed W8 model. The [phase timers](../tiles/README.md)
use different service and engine event boundaries. Prompt throughput
includes first-token sampling. Internal arithmetic can differ even
with identical files. These are directional comparisons.

| Artifact | Engine | First ms | Prompt tokens/s | Decode tokens/s | Wall output tokens/s |
| --- | --- | ---: | ---: | ---: | ---: |
| Original BF16 | rc22 | 90.12 | 1,588 | 49.47 | 46.90 |
| Original BF16 | vLLM | 34.53 | 4,143 | 48.62 | 48.09 |
| Mixed W8 | FP16 experiment | 32.78 | 4,365 | 87.24 | 84.67 |
| Mixed W8 | vLLM | 33.76 | 4,238 | 84.30 | 81.89 |

Original BF16 decode led by 1.77% but prompt throughput trailed by
61.68%. The mixed experiment led by 2.99% and 3.49% on prompt and
decode respectively. The earlier fitted W8 worker decoded 88.41
tokens/s on the same panel. The wider weights cost throughput.

## Artifact and quality

The external fixture starts with the fitted W8 artifact. In layers
0 and 35 replace each attention Q, K, V and output projection's packed
codes, scale and shape with the corresponding BF16 source weight.
List their exact module names in the [config](config.json.gz) and update
the index. The [tensor audit](tensors.json) verified the eight restored
weights and the 878 other tensors by shape, type and content hash.
The checkpoint grew by 52,393,856 tensor bytes.

The first two columns below use the original questions and the other
two use the second panel frozen in 5ef3cf5c. Both sets have now informed
development. A future accuracy claim needs new questions. Each column
scores the first token on 384 questions with invalid letters counted
as errors. The panels share a worker process in the order shown.

| Engine and artifact | Plain | Prefix | Second plain | Second prefix |
| --- | ---: | ---: | ---: | ---: |
| Original BF16 reference | 136 | 168 | 155 | 180 |
| FP16 experiment, fitted W8 | 137 | 168 | 148 | 183 |
| FP16 experiment, mixed W8 | 138 | 168 | 149 | 183 |
| vLLM, mixed W8 | 138 | 168 | 149 | 183 |
| rc23, mixed W8 | 137 | 168 | 149 | 183 |

The FP16 experiment and vLLM differed on just one first token and
both missed that question. Against the original BF16 reference the
second plain panel still loses six correct answers. The rc23 split
client run measured 58.62 ms for one token, 2,441 prompt tokens/s
and 88.33 estimated subsequent tokens/s. It used separate one-token
and 64-token requests, so the rate is not a direct phase measurement.

## Reproduction

Use the [previous setup](../half/README.md) and its four question files
(panel.json, prefix.json, held-plain.json and held-prefix.json). Export
absolute paths BIN20, BIN22, BIN23, BF16, FIT, MIX and VLLM for the
three CLI versions, original BF16 model, fitted W8 model, mixed model
and vLLM Python. Test from a clean checkout with CUDA 13. The weights
are external. The offline checks below verify the supplied tensors
and the archived [summary](summary.json) separately.

```bash
T=replays/benchmarks/native_stock
Z=replays/evidence/agent-mix/bfprobe
python3 "$T/check_mixed_files.py" "$BF16" "$FIT" "$MIX"
python3 "$T/check_mixed.py" "$Z"
bash "$Z/replay.sh"
archive=$(dirname "$(dirname "$BIN23")")
python3 extensions/dense-cuda/tests/w8_layout.py "$archive"
python3 extensions/dense-cuda/tests/mixed_layout.py "$archive" "$BF16"
sh extensions/dense-cuda/tests/check.sh "$archive" "$MIX" qk-norm
```

The inspector tests cover incomplete fused groups, unknown or duplicate
names and storage mismatches. Scalar and tensor prefill followed by
eight-token greedy generation matched CPU FP64 for both the synthetic
three-layer fixture and the real mixed model in rc23.
