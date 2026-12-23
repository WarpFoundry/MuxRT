# Native replay of independently lowered checkpoints

## Installed candidates

For an installation recorded by check-bundle.sh, pass its installed
file manifest. Use the original questions and both graph outputs for
the selected size. The manifest must identify one host and one worker
for each plugin. Run from this directory with trusted inputs.

```sh
manifest=../hyperflare-bf16/installed-0efcfcf2/bundle/installed.sha256
bash replay.sh --installed "$manifest" "$HOST" "$PAIR_DIR" "$SOURCE_CHECKPOINT" "$QUESTIONS" "$SIZE"
```

This mode checks the gated-blocks worker for graph imports and the
hybrid worker for direct imports. It compares every response with
the same archived byte stream as the earlier candidate. Each stream
contains 828 forward and reverse responses plus 20 responses from five
continuation scenarios. These are equivalence tests. A matching result
preserves any existing disagreement with the independent peer.

### Earlier candidate

We repeated all nine imports with the [MuxRT d27ac834 archives](../hyperflare-bf16/partial-prefill/archives.sha256)
and the [AxonMill ed26c93 wheel](https://github.com/WarpFoundry/AxonMill/tree/main/evidence/paired-checkpoints/ed26c93).
Each process returned 848 responses. All 7,632 matched the archived
streams byte for byte, including token log probabilities. This preserves
the two missed reference answers on 2B and four on 4B. Hyperflare was
not involved in the replay.

Use the following command for each size (0.8, 2 and 4). It checks
the host and each imported worker against the candidate binary hashes,
then compares every response with the verified archive.

```sh
bash replay.sh --candidate "$HOST" "$PAIR_DIR" "$SOURCE_CHECKPOINT" "$QUESTIONS" "$SIZE"
```

## Original recordings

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
