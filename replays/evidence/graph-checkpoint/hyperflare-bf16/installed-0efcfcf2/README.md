# Installed decoder archives from 0efcfcf2

On 2026-12-23 we built the standard Linux runtime and builder from a clean
source archive. The ed26c93 AxonMill wheel rebuilt both Qwen3.5-0.8B
checkpoints and the synthetic decoder fixture. All six lowered files and
eight fixture inputs matched the archived digests. The hybrid worker
matches the [2B and 4B prefill study](../staged-residual/).

We used check-bundle.sh with base residency, fresh Hyperflare 0.7.8
processes, direct import, frozen topology, and Qwen3.5-2B as the second
resident model. The peer executable, arguments and exported weights match
the [earlier candidate](../paired-candidate/). Scheduler cost persistence
was off. Timed requests alternated on one RTX 5060 Ti 16 GiB. Both sides
used the same BF16 weights and KV, greedy decoding, 1024 context,
concurrency one and no speculative decoding, pruning or prefix reuse.

Both graph paths passed the 24 combined service latency comparisons and
sampled 1648 MiB against the peer's 1658 MiB. MuxRT retained all 109
required answers across 85 prior captures. Hyperflare answered 106 of 384
correctly. The strict result remains negative. For question 4832 (559
tokens) both processes chose token 35, but the peer returned log
probabilities of −1.696009 and −1.641262. MuxRT returned −1.641317 both
times. The timing and quality panels were used during development.

Run `bash check.sh QUESTIONS` with the original question file to recompute
the history, paired report and verdict. Expect false and exit status 1.

## Device measurements and lifecycle

Device prefill medians in milliseconds exclude transport. The service
table in the root README includes transport and first-token sampling.

| Input tokens | Torch Export | ONNX |
|---:|---:|---:|
| 16 | 4.240 | 4.245 |
| 128 | 5.436 | 5.443 |
| 512 | 15.066 | 15.089 |

The 300-cycle lifecycle run took 61.57 seconds. At 122 samples per
worker, the two workers stayed at 2414 and 5838 MiB. The direct
checkpoint also matched both imports in forward and reverse order,
and the three paths returned identical scored continuations. The
synthetic topology check matched all 88 generated positions.

## Three import paths on the installed runtime

All 7632 responses matched the archived byte streams, including the
log probabilities. Each of the three sizes ran 848 requests through
each of direct SafeTensors, Torch Export and ONNX. The [replay command](../../import-replay/)
checks the installed host and workers. The [stream hashes](responses.sha256)
use logical paths by size. The [export reports](exports.json) come from
the ed26c93 wheel. We checked each lowered file against the corresponding
[AxonMill manifest](https://github.com/WarpFoundry/AxonMill/tree/02037ec/evidence/paired-checkpoints)
before replay. The 4B export ran in a separate 14 GiB memory scope with
swap disabled. Only 0.8B was compared live against Hyperflare in this run.
