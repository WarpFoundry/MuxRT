# BF16 autoregressive release check with paired imports

MuxRT 7eefb64e and AxonMill a6527d5 on one RTX 5060 Ti (sm_120).
The checkpoint, panel and [measurement settings](../deployed-stream/README.md)
are unchanged. Both imports reproduced the same [311 parameter audit](../deployed-stream/audit.json).
The optimizer now applies the SDK policy to both packages before sealing them.
No manual deployment edits or runtime overrides were used.

## Reproduce

Use the [dual-reference setup](../dual-reference/README.md#reproduce-the-captures)
and export the checkpoint at capacity 640. Build the standalone optimizer as
shown below. From MuxRT run these commands with Bash.

```bash
set -eu
(cd "$AXONMILL" && python3 -Bm axonmill.compilers.build_optimizer "$OPTIMIZER")
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --graph "$WORK/decoder.onnx" \
  --peer-graph "$WORK/decoder.pt2" --stream-turns 16 --output "$WORK/pair" \
  --prefill-rows 512 --pair-projections --fuse-rms-rotary --parallel-linear \
  --fuse-residual-rms --max-session-mib 512
for f in onnx pt2
do
  python3 -I "$AXONMILL/axonmill/compilers/check_weights.py" "$CHECKPOINT" \
    "$WORK/pair/$f" > "$WORK/$f-audit.json"
done
cmp "$WORK/onnx-audit.json" "$WORK/pt2-audit.json"
python3 -m replays.benchmarks.graph_release "$HOST" "$OPTIMIZER" \
  "$WORK/decoder.onnx" "$WORK/decoder.pt2" --pair "$WORK/pair" \
  --prompt $(seq 1 17) --count 17 > "$WORK/probe.json"
```

Run the quality and timing commands in the dual-reference setup for
each engine. Replace the two deployment arguments `"$WORK/onnx"` and
`"$WORK/pt2"` with `"$WORK/pair/onnx"` and `"$WORK/pair/pt2"`.
Keep the audit and export paths unchanged. Timing uses the ONNX deployment.
The [native replay](probe.json) checks both frontends through 17 generated
tokens including split prompts, continuation and fresh prefix replay.

## Recheck saved reports without a GPU

```bash
set -eu
D="$PWD/replays/evidence/graph-checkpoint/paired-stream"
LABELS="$PWD/replays/evidence/agent-mix/channel/labels.json.gz"
"$OPTIMIZER" verify-decoder-v1 "$D/probe.json" --require-pair --require-prefix-replay
(
  tmp=$(mktemp -d)
  trap 'rm -r -- "$tmp"' EXIT
  status=0
  "$OPTIMIZER" promote-decoder-v2 --details --labels "$LABELS" \
    --candidate paired "$D"/{vllm,sglang}-{answers,perf}.json.gz \
    > "$tmp/decision.json" || status=$?
  test "$status" = 1
  cmp "$tmp/decision.json" "$D/decision.json"
)
```

## Result

AxonMill [rejected this candidate](decision.json) with exit code 1 and
left no release directory. The compressed reports reproduced the decision
byte for byte. Both imports gave identical answers and scored 86/384.
Each peer scored 87/384. Against vLLM, MuxRT lost two correct answers and
gained one. Against SGLang it lost one and gained none. The other 20 and
18 differences respectively changed one wrong answer to another.

Ratios above one favor MuxRT. First token includes delivery and decode
covers the next 15 tokens. The table pools both launch orders. At 128
tokens against SGLang, one order failed the first-token check even though
the pooled ratio exceeds one.

| Reference | Input tokens | First token | Decode |
| --- | ---: | ---: | ---: |
| vLLM 0.35.0 | 16 | 1.699 | 0.932 |
| vLLM 0.35.0 | 128 | 1.174 | 0.925 |
| vLLM 0.35.0 | 512 | 0.957 | 0.898 |
| SGLang 1.0.0 | 16 | 1.468 | 0.883 |
| SGLang 1.0.0 | 128 | 1.011 | 0.901 |
| SGLang 1.0.0 | 512 | 0.877 | 0.857 |

Each engine repeated its own generations consistently. Of 24 timed
sequences, seven differed from vLLM and four from SGLang. Peak sampled
usage was 1634 MiB for MuxRT, 1762 MiB for vLLM and 2358 MiB for SGLang.
These results cover one Qwen3-0.6B checkpoint on one GPU.
