# Does disabling extra checkpoint work stabilize the reference?

On 24 December 2026 we ran seven fresh Hyperflare 0.7.8 processes on one RTX
5060 Ti 16 GiB. Five used a zero budget for optional scheduler checkpoint
work. Two of those five returned different log probabilities for the same
questions in reverse order. **The setting does not guarantee repeatability.**
This is a diagnostic comparison, not a change to the default release policy.

| Run | Extra work fraction | MuxRT / 384 | Hyperflare / 384 | Peer score changes | Timing passed |
|---|---:|---:|---:|---|---:|
| Peer alone | 0 | — | 106 | None | — |
| Peer alone | 0.05 | — | 106 | 4896, 4832 | — |
| Peer alone | 1 | — | 106 | 4896 | — |
| Direct 1 | 0 | 109 | 106 | None | 12/12 |
| Direct 2 | 0 | 109 | 106 | 4896, 4832 | 12/12 |
| Torch Export | 0 | 109 | 106 | 4896, 4832 | 12/12 |
| ONNX | 0 | 109 | 106 | None | 12/12 |

All seven services repeated their chosen answers. All four MuxRT runs
matched one another on IDs and scores, including the timing requests.
All retained the [109 required answers](retention.json) from the source,
live comparison and 87 historical captures. These are development questions.
The [joint verdict](graphs/report.json) still fails. Each graph ran against
its own independent reference, so a change in the peer cannot be attributed
to the graph frontend. No graph launches were traced here.

## Protocol

Use the same Qwen3.5-0.8B weights and tokenizer, BF16 weights and KV,
one session, 1024 context, greedy top-1, no pruning, draft or prefix reuse.
Use the [greedy deployment](../greedy/) with weight verification, balanced
policy, no scheduler cost cache and a 4G peer memory limit. Pass a TOML
file with the following contents via flare --config before the run command.
Replace 0 with 0.05 and 1 for the other two controls.

```toml
[server]
scheduler_checkpoint_extra_work_fraction = 0
```

The three solo runs used the [pinned client](../direct-2b-4b/prepare-client.sh).
For the direct runs, import the original checkpoint with the a61f45d6 runtime
and apply base-budget.sh. Use the loopback client from a54be00e in timing,
quality, timing order, alternating the two services. Each timing pass has
two warmups and eight measurements per length (16, 128, 512). Compare the
first token and next 15 tokens separately. Quality covers 384 questions
in both directions. The two compressed direct traces store those three
records in chronological order.

Use AxonMill 78973f1 hybrid-bundle with --capacity 1024 --paired, then
run-paired.sh --base-only --fresh-peer with the same runtime and zero
budget launcher. Both graph runs sampled peaks of 1,648 MiB for MuxRT
and 1,658 MiB for Hyperflare. The weight audit matched 1,504,791,232 bytes.

Run `bash recheck.sh /path/to/questions.json` to recompute the comparisons
and [restart checks](summary.json). A successful replay reproduces the
recorded failures as well as the passes.
