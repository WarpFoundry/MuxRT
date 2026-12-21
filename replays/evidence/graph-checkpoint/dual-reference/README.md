# One BF16 deployment against two single-stream references

The test runs the same Qwen3-0.6B checkpoint on one RTX 5060 Ti. The
Torch and ONNX imports independently match 311 source parameters and
produce byte-identical worker, manifest and weight files. Both use one
session, a 640-token context, BF16 compute and KV cache, unpruned weights,
greedy generation, no speculative decoding and no cross-request prefix reuse.
External engines read the original checkpoint directly. Hardware, driver,
engine versions, runtime settings and package digests are in the raw reports.

The 384-question panel uses the original tokenizer and frozen labels. Each
engine answers in both directions. All answers must be present and stable.
The single-token quality request uses final-only output. The timing panel
uses different inputs, the same 30 generated prompts per process and 16
output tokens per request. The first six requests warm up all three
lengths. Each reference then has 24 measured requests per process in
MuxRT/reference/reference/MuxRT order. First-token time includes dispatch
and delivery. Decode uses the remaining 15 tokens. MuxRT resumes after the
first token. Both reference clients forward the first token and final result.
NVML samples process-group memory every 10 ms and may miss shorter peaks.

The external KV pools use 16-token pages. vLLM reserves one extra page.
SGLang 1.0.0 subtracts one page and one token after rounding up the prompt
length in `BaseTokenToKVPoolAllocator.max_new_tokens_for_memory`. With
656 slots, it returned zero tokens for question 138 (627 prompt tokens).
The final quality **and** timing runs reserve 672 slots for SGLang.
No question was truncated or excluded. Both references keep CUDA graphs
enabled. vLLM explicitly includes the measured prompt sizes. SGLang chooses
its own capture sizes.

## Decision

AxonMill 0d88c13 [recomputed both comparisons](decision.json) from
the four raw reports. Its standalone [promotion command](promotion.json)
returned 1, selected no candidate and left the release path absent.

| Reference | Prompt IDs | First-token speedup | Decode speedup |
| --- | ---: | ---: | ---: |
| vLLM 0.35.0 | 16 | 1.628 | 0.872 |
| vLLM 0.35.0 | 128 | 1.144 | 0.871 |
| vLLM 0.35.0 | 512 | 0.901 | 0.854 |
| SGLang 1.0.0 | 16 | 1.420 | 0.832 |
| SGLang 1.0.0 | 128 | 1.020 | 0.855 |
| SGLang 1.0.0 | 512 | 0.860 | 0.816 |

Ratios are pooled reference time divided by MuxRT time. Both launch
orders must also reach 1.0 separately. At 128 tokens the MuxRT-first
ratio against SGLang was 0.994. Peak memory was 1634 MiB for MuxRT,
1852 MiB for vLLM and 2358 MiB for SGLang. The two MuxRT frontends
returned identical answers, scoring 86/384 against 87/384 for each
reference. They lost two answers and gained one against vLLM, and
lost one against SGLang. On the unrelated timing panel, 7 of 24
sequences differed from vLLM and 4 of 24 from SGLang. Both captures
returned identical native sequences. These results apply to this
one BF16 workload. No FP4, multi-request or cross-architecture claim
follows from it.

## Recompute from saved evidence without a GPU

Run in MuxRT with absolute AXONMILL and empty WORK directories.

```sh
D="$PWD/replays/evidence/graph-checkpoint/dual-reference"
LABELS="$PWD/replays/evidence/agent-mix/channel/labels.json.gz"
for f in "$D"/*.json.gz; do gzip -dc "$f" > "$WORK/$(basename "$f" .gz)"; done
(
  cd "$AXONMILL"
  python3 -Bm axonmill.compilers.qualify_decoder "$LABELS" \
    "$WORK/vllm-answers.json" "$WORK/vllm-perf.json" \
    --second "$WORK/sglang-answers.json" "$WORK/sglang-perf.json" > "$WORK/decision.json"
  python3 -Bm axonmill.compilers.build_optimizer "$WORK/optimizer"
)
cmp "$WORK/decision.json" "$D/decision.json"
status=0
"$WORK/optimizer" promote-decoder-v2 --labels "$LABELS" --candidate paired \
  "$WORK/vllm-answers.json" "$WORK/vllm-perf.json" \
  "$WORK/sglang-answers.json" "$WORK/sglang-perf.json" > "$WORK/promotion.json" || status=$?
test "$status" = 1
cmp "$WORK/promotion.json" "$D/promotion.json"
```

## Reproduce the captures

From MuxRT, set absolute paths for HOST (native-chat build with sm_120
graph builder), AXONMILL, CHECKPOINT, WORK (empty directory), and PANEL
(the [frozen prefix panel](../../agent-mix/channel/README.md#quality)).
Use a Python environment with Torch, ONNX and Transformers for export.

```sh
python3 "$AXONMILL/axonmill/compilers/export_decoder.py" "$CHECKPOINT" "$WORK" --capacity 640
"$HOST" import --graph "$WORK/decoder.onnx" "$WORK/base"
python3 -I "$AXONMILL/axonmill/compilers/prefix.py" "$WORK/base" "$WORK/plan.json" \
  --greedy --prefill-rows 512 --pair-projections --fuse-rms-rotary
for f in onnx pt2; do
  "$HOST" import --graph "$WORK/decoder.$f" "$WORK/$f" --plan "$WORK/plan.json"
  python3 -I "$AXONMILL/axonmill/compilers/check_weights.py" "$CHECKPOINT" "$WORK/$f" > "$WORK/$f-audit.json"
done
cmp "$WORK/onnx-audit.json" "$WORK/pt2-audit.json"
for f in worker weights.bin muxrt_model.json; do
  cmp "$WORK/onnx/package/$f" "$WORK/pt2/package/$f"
done
```

Run the following once per reference, with ENGINE set to sglang or vllm
and the matching Python environment active. Keep other GPU jobs idle.

```sh
python3 -m replays.benchmarks.graph_quality "$HOST" "$CHECKPOINT" "$PANEL" \
  "$WORK/onnx" "$WORK/onnx-audit.json" "$WORK/pt2" "$WORK/pt2-audit.json" \
  --frontends "$WORK/decoder.onnx" "$WORK/decoder.pt2" --reference "$ENGINE" > "$WORK/$ENGINE-answers.json"
set --
if [ "$ENGINE" = vllm ]; then set -- --capture-lengths; fi
python3 -m replays.benchmarks.graph_baseline "$HOST" "$WORK/onnx" "$CHECKPOINT" \
  "$WORK/onnx-audit.json" --capacity 640 --reference "$ENGINE" "$@" > "$WORK/$ENGINE-perf.json"
```
