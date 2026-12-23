# Native replay of independently lowered checkpoints

For each size, the direct SafeTensors import and both AxonMill imports
returned byte-identical response streams. The tests used a MuxRT 0.2.0
host with the native generation worker rebuilt at 8c313524, one RTX 5060 Ti
16 GiB, context 1024, one session, BF16, greedy top-1, no pruning or draft
tokens. See [binary hashes](../native-resume/binaries.sha256) and
[AxonMill export fingerprints](https://github.com/WarpFoundry/AxonMill/tree/5cad2c2/evidence/paired-checkpoints).

| Qwen3.5 | Three stream hashes | Correct per order | Resume cases per import |
|---|---|---:|---:|
| 0.8B | [0.8](0.8.sha256) | 109/384 | 5 |
| 2B | [2](2.sha256) | 131/384 | 5 |
| 4B | [4](4.sha256) | 185/384 | 5 |

Each of nine fresh native processes returned 848 responses.

- The first 414 cover 30 synthetic prompts with 16 generated IDs each
  and 384 single-token questions. The next 414 repeat them in reverse.
  The verifier checks all 1,728 generated positions and log probabilities
  against the [direct baseline](../hyperflare-bf16/resident-views/).
- The last 20 compare uninterrupted generation against a 1 + 7 + 8 split
  on five prompt lengths, including a full 1024-position cache. Partial
  positions, IDs and scores must match the [continuation records](../native-resume/).

Only one compressed copy of each matching stream is stored. Run
`for n in 0.8 2 4; do bash verify.sh "$n" || exit 1; done` here with jq,
Bash and GNU utilities. This verifies the recorded hashes and contents.
Use the following to repeat all three imports for one size with the exact
worker. The pair directory contains separate pt2 and onnx subdirectories.

```sh
bash replay.sh "$HOST" "$PAIR_DIR" "$SOURCE_CHECKPOINT" "$QUESTIONS" 2
```

The test uses [the original Hyperflare panel](../hyperflare-baseline/samples.json)
and the local questions file matching the [two input hashes](../hyperflare-bf16/direct-2b-4b/panels.sha256).
It does not time the services or start Hyperflare. Matching a direct run
preserves its known peer losses. The 2B and 4B results still fail answer
retention. These records predate any subsequent changes to tied weight storage.
