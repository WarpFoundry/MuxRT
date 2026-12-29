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
The initial speed replay did not include the question panels. Earlier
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

## Follow-up quality and timing runs

A fresh build from f3bd613a ran both frozen 384-question panels and then
the five-round speed probe using **the same installed executable**. The
[accuracy report](accuracy.json) retains panel and response digests.
Both response files matched the preceding span worker byte-for-byte.
MuxRT answered 246 development and 247 holdout questions correctly.
The earlier signed Flare raw top-one diagnostic answered 239 and 248
respectively, including 18 and 19 questions MuxRT missed. Matched
accuracy remains unverified.

The [hash list](qa.sha256) identifies the timing client and worker pairs.
The qa5 run used previous-client and new/package/worker. Stripping the
file/debug symbols from that worker produced fan/no-debug. This file was
byte-identical to both independent builds recorded in rebuilt.sha256 and
to the installed worker for stable5. The stable5 run used the client from
d2935bc4 and the build procedure from 344fc3ca. The 768 questions ran
on the unstripped worker only. The stripped worker passed the five-length
scored resume test.

| Run | 16 TTFT / decode | 128 TTFT / decode | 512 TTFT / decode |
|---|---:|---:|---:|
| [qa5](qa5.json) | 289.75 / 47.92 | 976.78 / 48.20 | 2,971.67 / 35.21 |
| [stable5](stable5.json) | 214.57 / 51.32 | 790.81 / 41.64 | 2,906.84 / 35.22 |

Units are milliseconds and tokens/s. All 90 requests matched the earlier
worker's token IDs and log probabilities. The timing variance between
runs prevents attributing a performance gain to the build change.
The input manifest verified before and after the runs. Both panels and
both probes peaked at 14,274 MiB of sampled process-tree VRAM. These
measurements do not close the Flare comparison.
