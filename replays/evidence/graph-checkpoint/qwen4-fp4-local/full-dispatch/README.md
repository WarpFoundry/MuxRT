# Joint dispatch for complete prefill tiles

The mixed worker groups projections with the same input and encoding into
at most two launches per complete eight-row tile. Scalar outputs and
four-channel outputs use separate grids so each retains its reduction
layout. The scheduler maps each block to a target and a local output
offset. It shares the existing activation buffer. It allocates no packed
weights, persistent state or additional workspace. Short grants keep
the existing path, including single-token decode.

## Service replay on RTX 5060 Ti

Both workers were rebuilt locally. The control uses revision 70dc92b9.
See [binary hashes](binaries.sha256) and the earlier
[reproduction procedure](../lookup-tiles/#reproduction). Use the same
512-row plan and checkpoint. The control ran first, then the candidate.
Each used a new process and five rounds with two warmups per length in
each round. Run ./check.sh to reproduce the summary from archived replies.

| Input | Control TTFT, ms | Joint TTFT, ms | Control decode, tok/s | Joint decode, tok/s |
|---:|---:|---:|---:|---:|
| 16 | 223.35 | 192.94 | 50.11 | 51.14 |
| 128 | 879.62 | 791.34 | 52.14 | 57.88 |
| 512 | 2,708.70 | 2,480.11 | 46.93 | 45.04 |

The 512-token decode rate was 4% lower. These sequential service runs
are sensitive to machine load. They do not establish a change in decode
performance caused by the prefill code. Process-tree VRAM samples peaked
at 14,274 MiB in both runs. The resource summaries count incomplete
samples. GPU identifiers are normalized to GPU-0.

The 90 requests matched the prior worker at all 1,440 generated positions
for both IDs and log probabilities. The expanded native check compares
alternating narrow and wide outputs against separate launches for grants
of one through eight rows, including shifted weight pointers. Run
extensions/mixed-moe/check-experts.sh with the checkpoint and its layout.

## Activity trace

A separate CUPTI run reproduced all nine sequences and scores from
the first candidate round. Compared with the [previous trace](../lookup-tiles/after.json),
each complete tile saved 199 launches across the stack. At 512 input
tokens the count fell from 137,629 to 124,893. Both traces transferred
713,947,136 bytes to the GPU. Total kernel duration fell from 2.042 to
1.870 seconds, while the full traced span increased from 2.583 to
3.072 seconds with more idle time. The kernel table records summed
nanoseconds, invocation count and symbol for this prefill only.

The scored resume test matched all five isolated lengths from 16 to
1,009 tokens. Read-only input verification matched before and after.
This replay did not repeat the 768-question evaluation. Earlier
Flare samples in the diagnostic reports use different sampling, draft
and cache settings. The matched performance and accuracy gates remain open.

## Worker reproducibility

Rebuilding f3bd613a twice produced different worker digests. The two
files differed at three byte positions in the temporary NVCC source
filename in the ELF symbol string table. Fixing the NVCC random seed
alone left that filename in place. The build now uses GNU strip
with --strip-debug after linking. On this host the defined function
names and addresses matched before and after stripping. The two previous
builds also became byte-identical to the new builds after the same step.

With the same toolkit, host compiler, source, target and plan, run
the following from the repository root. The script compares both
files byte-for-byte across separate temporary directories and prints
their hashes. [Local results](rebuilt.sha256) apply to this toolchain
only. The earlier service files retain their original binary identities.

```bash
bash extensions/mixed-moe/check-rebuild.sh \
  replays/evidence/graph-checkpoint/qwen4-fp4-local/placement-trials/broad-plan.json
```
