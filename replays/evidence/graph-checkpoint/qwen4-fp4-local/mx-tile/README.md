# Native block-scaled MXFP8 trial on RTX 5060 Ti

The [isolated worker](../../../../benchmarks/decoder_panel/mx-tile/) uses
SM120a Tensor Cores for aligned MXFP8 projections. The default worker
remains unchanged. The experiment retains the same per-32 power-of-two
activation scales, weight bytes, block scales, allocation, routing policy,
KV format and recurrent state. Four warps accumulate different K blocks
via block-scaled MMA, then combine their FP32 outputs. This changes the
reduction order and intermediate arithmetic.

[AxonMill 139fe39](https://github.com/WarpFoundry/AxonMill/commit/139fe39)
checked all original mixed shards, including reserved FP8 encodings.
Recompiling with a 14,848 MiB device budget, 11,264 MiB host cap,
min-host placement, 512-token fit, float8_e4m3fn KV and nvfp4 MoE
prefill reproduced the [existing plan](../placement-trials/broad-plan.json)
byte-for-byte. The worker built by the replay script was identical to
the installed worker used for timings and questions. See [digests](binaries.sha256).

## Five service rounds

Each cell shows median time to first token in ms and subsequent decode
tokens/s over 15 intervals. Both MuxRT runs used the same speed client,
45 requests and two warmups per length per round. The baseline was
captured separately, so these are descriptive measurements.

| Worker | 16 | 128 | 512 |
|---|---:|---:|---:|
| [Default](../full-dispatch/stable5.json) | 214.57 / 51.32 | 790.81 / 41.64 | 2,906.84 / 35.22 |
| [MXFP8 MMA](mx-5.json) | 188.44 / 53.71 | 695.44 / 33.94 | 2,129.62 / 48.30 |

Only five of the 45 sequences exactly matched the default worker.
The different continuations also change routing and cache demand.
Comparing these runs cannot isolate a kernel or scheduling speedup.
The separate [resume check](mx-resume.json) matched the trial's own
uninterrupted IDs and scores at all five lengths. Flare columns reuse
the [earlier diagnostic](../flare-local/). The signed core used sampling
and drafts. Its raw highest-scoring option is a diagnostic reference.

## Frozen question panels

| Split | Default correct | Trial correct | Newly correct | Previously correct lost | Reference-correct missed, default → trial |
|---|---:|---:|---:|---:|---:|
| [Development](development.json) | 246 | 240 | 19 | 25 | 18 → 24 |
| [Holdout](holdout.json) | 247 | 245 | 15 | 17 | 19 → 20 |

The two panels had 384 questions each. Among questions answered correctly
by the Flare raw winner, the trial recovered 15 and lost 22 relative to
the default worker. Across all questions it lost 42 previously correct
answers and gained 34. The accuracy requirement failed. Do not promote
the experimental arithmetic based on timing alone. Run ./check.sh to
reconcile the summaries against the earlier worker and archived logs.

## Separate device trace

On the 512-token request, total MXFP8 projection and activation duration
was 255.35 ms across 20,230 kernel launches, compared with 568.88 ms
across 22,150 in the [earlier trace](../full-dispatch/kernels.tsv).
The [kernel table](kernels.tsv) uses nanoseconds and counts. The full
[device span](device.json) was 2,603 ms, including 1,056 ms idle.
Total host-to-device traffic also changed from 713,947,136 to
643,168,256 bytes. Different expert choices can affect this traffic.
The [sampled process tree](resources.json) peaked at 14,274 MiB VRAM
during service and both panels. Samples can miss short-lived processes.

The worker and activation rules were checked against the original
[format reference](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/hyperflare_recipes/reference/qwen38_quant.py#L306-L317).
The signed service's reduction and rounding order remains unverified.
Run the speed client's CUPTI procedure with the same deployment for a
fresh trace. Original input digests matched before and after all runs.
