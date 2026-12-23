# BF16 comparisons on one GPU

The local reference is Hyperflare 0.7.8 on an RTX 5060 Ti with 16 GiB of
VRAM. Compare the same checkpoint, tokenizer, precision, pruning and decoding
settings. Count first-token latency and the next 15 tokens separately.
An extra correct answer cannot offset a lost reference answer.

## Latest direct tests

The [prefill graph workspace tests](../replays/evidence/graph-checkpoint/hyperflare-bf16/graph-workspace/)
compared two MuxRT runs per size with the two archived Hyperflare orders.
Both 2B and 4B passed all 12 latency comparisons. At 512 input tokens
the 4B first token took 84.82–85.03 ms against 85.12–85.17 ms. This small
lead needs confirmation with fresh reference runs. Both sizes still lost
correct answers. The 0.8B comparison in the main README retains the live
paired measurements with optional layer views disabled.

## Earlier builds

| Checkpoint | Method | Latency checks passed | Answer retention |
|---|---|---:|---|
| [Qwen3.5-0.8B](../replays/evidence/graph-checkpoint/hyperflare-bf16/fused-release/) | Paired | 24/24 | All 109 required answers retained |
| [Qwen3.5-2B](../replays/evidence/graph-checkpoint/hyperflare-bf16/direct-2b-4b/) | Sequential | 10/12 | 131 vs 130 correct, 2 reference answers lost |
| [Qwen3.5-4B](../replays/evidence/graph-checkpoint/hyperflare-bf16/direct-2b-4b/) | Sequential | 4/12 | 185 vs 189 correct, 4 reference answers lost |

The 384 questions were used during plan selection. These results cannot
estimate accuracy on unseen data. The sequential runs used direct loading
to fit each engine separately on the GPU. At 512 input tokens, 2B trailed
by about 0.35 ms over 15 decode steps. On 4B the decode gap was about 9%
across all three lengths. See the [measurement index](../replays/README.md)
for configuration details and other workloads.

A [subsequent SM120 worker test](../replays/evidence/graph-checkpoint/hyperflare-bf16/streaming-rows/)
improved 2B to 12/12 latency checks against the saved reference. The 4B
result remained 4/12. Both models still missed required answers. The table
above describes the original package.

The [budgeted view replay](../replays/evidence/graph-checkpoint/hyperflare-bf16/resident-views/)
retained 12/12 on 2B and reached 10/12 on 4B. All decode comparisons passed
with additional GPU memory. That build missed both 4B long-input first-token
comparisons and retained the original answer losses.

The [shared vocabulary measurements](../replays/evidence/graph-checkpoint/hyperflare-bf16/tied-rows/)
compare mandatory and full allocations at all three sizes. For a live
comparison with no optional layer views, pass `--base-only` before the host
argument to [run-paired.sh](../replays/benchmarks/decoder_panel/run-paired.sh).
The runner applies the same limit during device timing and service runs.
It stores each mandatory planner budget in `base-mib.txt`. Compare observed
process memory separately using the listener PID and `residency.json`.

## Check both sequential runs

From the repository root, use Bash and jq to score the archived reports.
The command prints a JSON matrix. Expect exit code 1 for these two runs.

```sh
panel=replays/benchmarks/decoder_panel
archive=replays/evidence/graph-checkpoint/hyperflare-bf16/direct-2b-4b
bash "$panel/check-sequential.sh" "$archive"
```

The sequential report's `pass` covers latency and retained answers.
`scores_stable` separately checks log probabilities in both question
orders and both timing rounds. The original Hyperflare traces changed
scores on one 2B question and two 4B questions without changing choices.
All three inputs exceeded 512 tokens. The missed reference answers had
91–212 input tokens. A sequential comparison alone cannot establish
paired release qualification.

The [cross-checkpoint experiment](https://github.com/WarpFoundry/AxonMill/tree/1a5263a/evidence/precision-interactions/cross-checkpoint)
tested sequential recurrence and matrix projections independently. Neither
worker preserved all required answers across the three checkpoints.

For a new local measurement, use the installed host, both original checkpoint
directories under one model root, the original 384-question file and a new
output path. The questions are supplied separately. Their digest is recorded
in [panels.sha256](../replays/evidence/graph-checkpoint/hyperflare-bf16/direct-2b-4b/panels.sha256).
Install Go, patch and GNU coreutils. Allow temporary space for the larger
import. Run on an idle GPU with the same [settings](../replays/evidence/graph-checkpoint/hyperflare-bf16/direct-2b-4b/method.md).

```sh
panel=replays/benchmarks/decoder_panel
bash "$panel/run-sequential.sh" /path/to/bin/muxrt "$HOME/models" /path/to/questions.json new-run
bash "$panel/check-sequential.sh" new-run >matrix.json
```

The runner verifies weight, tokenizer, client and panel hashes before use.
It records host and worker digests and deletes temporary deployments.
The checker expects the runner's filenames. It compares both models with
the saved Hyperflare reports. It cannot authenticate independently supplied
reports or detect changed GPU conditions. Exit codes apply to the entire matrix.

| Code | Meaning |
|---|---|
| 0 | Both models retain every required answer in both orders and pass all 12 latency checks each. |
| 1 | At least one answer was lost or one latency exceeded the saved median. |
| 2 | The comparison is invalid, incomplete or unstable. |

For a fresh comparison, use an isolated local reference launcher per size.
Each launcher must exec the pinned Hyperflare binary directly with
`run ABSOLUTE_CORE`, the single-session settings in the original study,
`--verify-weights` and `--no-scheduler-cost-cache`. Bind to 127.0.0.1
on port 18789. Use the same GPU and run the engines one at a time.

```sh
mkdir reference
for size in 2 4; do
    bash "$panel/run-reference.sh" "$size" "$HOME/models/Qwen3.5-${size}B" \
        "$PEERS/$size/core" "$PEERS/$size/run.sh" "$QUESTIONS" "reference/$size"
done
bash "$panel/check-sequential.sh" --fresh reference new-run >fresh.json
```

The reference driver verifies the original checkpoint and exported weight
files, then starts and stops its own peer. It reconstructs the pinned Go
client from the archive and verifies both source hashes. The fresh check
uses new latency medians and requires retention of both current and archived
peer answers. It also returns 1 on score drift in either engine. Keep the
archived matrix as a separate result.

CI tests the checker against known outcomes. A green CI run does not qualify
a new runtime build. Repeat both engines on matching hardware for a new claim.
