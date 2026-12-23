# Installed graph comparison with an external memory policy

**Rejected on quality and speed.** On 2026-12-21 an RTX 5060 Ti ran the
memory archives from the [mixed replay](../../external-mixed/README.md),
the same optimizer and external strategy, and Qwen3-0.6B in BF16. The
Torch capture used the offline ATen migration with exact example parity.
Both imports passed the checkpoint audit for 311 parameters. The choice
receipt, native manifest and worker matched byte for byte. The deployment
used the selected 32-row prompt block. Its inspected workspace was
83,757,568 bytes compared with 114,698,752 bytes for the seed. No seed
timings were taken, so the cause of the shortfall is undetermined.

Run the [installed comparison](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#外部策略的双入口性能与质量对照)
with AxonMill 024cb23. Recheck the [performance](perf.json) and
[quality](answers.json) reports from the MuxRT root using

```sh
r="$PWD/replays/evidence/graph-checkpoint/external-frontends"
labels="$PWD/replays/evidence/agent-mix/channel/labels.json.gz"
(cd "$AXONMILL" && python3 -B -S -m axonmill.compilers.qualify_decoder \
  "$labels" "$r/answers.json" "$r/perf.json" --require-pass)
```

Expect exit 1 and [these failures](parity.json). The ONNX deployment was
timed in both launch orders against vLLM 0.35.0, with two warmups then
eight samples per length per process. The ratios below combine both orders.
The first-token interval includes client overhead. Decode covers 15 further
tokens. Both use greedy generation without pruning or speculation.

| Prompt tokens | First-token speed ratio | Decode speed ratio |
| ---: | ---: | ---: |
| 16 | 1.665 | 0.853 |
| 128 | 0.438 | 0.845 |
| 512 | 0.216 | 0.826 |

The sampled peak was 1474 MiB versus 1842 MiB. Seven of 24 timed
trajectories differed. On 384 separate labelled prompts both native
deployments returned the same IDs in forward and reverse order, scoring
86 against 87. Two correct reference answers were lost and one gained.
The calibrated stock checkpoint results use a different path and workload.
