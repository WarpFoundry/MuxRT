# Joint graph and history selection

MuxRT 2219f3da and AxonMill 6d1a15e. One NVIDIA RTX 5060 Ti.
Same unpruned BF16 checkpoints for native, vLLM and SGLang. One active
session, greedy sampling, speculation and prefix reuse disabled. Use the
[dual-reference protocol](../dual-reference/) for reference environments.
The runtime is the ar-KQ6ISML4 decoder host with a builder and CUDA worker
built from 2219f3da. Both graph sources use the same installed worker.

## Internal selection

Each run includes the seed, paired and combined graph plans, with either
paged or contiguous full history. The GPU and stream settings stay fixed.
The second holdout panel uses different prompts. The following ratios
come from the holdout scores and use the original paged seed as denominator
for throughput. They do not compare against an external engine.

| Checkpoint | Combined paged first / decode | Combined contiguous first / decode |
| --- | --- | --- |
| SmolLM2-135M-Instruct | 1.031 / 1.080 | 1.090 / 1.092 |
| Qwen3-0.6B | 1.030 / 1.045 | 1.041 / 1.051 |

Both selected combined_contiguous. Comparing the two columns isolates the
layout change within this experiment. The decoder scores for the selected
plan are about 1.1% and 0.6% higher respectively than the combined paged
scores. The original seed comparison includes the graph rewrites as well.
The internal score uses the measurement panels and cannot guarantee parity
at every length.

## Reproduce

Use an empty WORK directory per model. From MuxRT set PANELS to the absolute
path of replays/evidence/graph-checkpoint/phase-providers. Export the two
graphs together with AxonMill export_decoder at capacity 640. The commands
below take the resulting directory as EXPORTS. Preserve it under the pair
for the [external qualification runner](../measured-qualification/).

```sh
P="$WORK/pair"
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --graph "$EXPORTS/decoder.onnx" \
    --peer-graph "$EXPORTS/decoder.pt2" --prefill-rows 512 --stream-turns 16 \
    --max-session-mib 512 --measure-plans "$PANELS/screen.json" "$PANELS/holdout.json" \
    --output "$P"
cp -a "$EXPORTS" "$P/exports"
"$OPTIMIZER" audit-decoder-v1 "$CHECKPOINT" "$P/onnx" --peer "$P/pt2" > "$P/weight-audit.json"
```

Use the [converted question panel](../bf16-suite/) for SmolLM2. Keep the
original 384 questions for both models. Pass the corresponding labels
to the runner. A consumer does not need the exported graphs, optimizer
or any profiling tools to run the selected deployment.

## GPU time

Build the [CUPTI collector](../bf16-suite/) from AxonMill ddd40ac. Use
the same profile command with the additional flag `--trace-copies`.
One warmup and four measured requests per prompt length. The six reports
match the selected physical plan, stream profile, worker and weight digests.
Kernels accounted for 94.5–98.1% of the decode interval. No explicit
memcpy was observed between the first feedback kernel and the last
sampling kernel. This excludes result delivery. It does not measure
device memory bandwidth, GPU occupancy or the exact share of CPU scheduling.

## External qualification

Neither measured pair qualified. Values below are pooled reference latency
divided by native latency at 16, 128 and 512 prompt tokens. Decode covers
the next 15 IDs. Both launch orders must pass independently. Correct counts
are out of 384 for each checkpoint. ONNX and Torch agree on the totals.

| Model | Reference | Correct native / reference | First token | Decode |
| --- | --- | --- | --- | --- |
| Qwen3 | vLLM | 86 / 87 | 1.552 / 1.099 / 0.908 | 0.943 / 0.936 / 0.912 |
| Qwen3 | SGLang | 86 / 87 | 1.414 / 0.991 / 0.851 | 0.895 / 0.913 / 0.871 |
| SmolLM2 | vLLM | 44 / 43 | 2.399 / 1.988 / 0.890 | 0.932 / 0.923 / 0.843 |
| SmolLM2 | SGLang | 44 / 44 | 2.375 / 2.046 / 1.049 | 0.825 / 0.867 / 0.786 |

Both checkpoints lost individual answers relative to SGLang. Recompute
the suite from MuxRT with the same optimizer. Exit 1 indicates a valid
failure. Each model directory also contains the separate promotion decision
and the original measurement files for promote-decoder-v2.

```sh
D=replays/evidence/graph-checkpoint/joint-history
"$OPTIMIZER" check-decoder-suite-v1 \
  --workload qwen replays/evidence/agent-mix/channel/labels.json.gz "$D/qwen" \
  --workload smol "$D/smol/labels.json.gz" "$D/smol"
```
