# Fresh independent 2B and 4B comparisons

On 2026-12-23 we rebuilt two independent Hyperflare 0.7.8 deployments
and tested the d27ac834 MuxRT archives on the same RTX 5060 Ti 16 GiB.
The [original baseline](../direct-2b-4b/) remains intact. Both sets of
correct peer answers count toward retention. This development panel
was used in previous tuning.

## Results

| Size | MuxRT correct | Fresh peer correct | Lost vs fresh | Lost vs archive | Distinct losses | Latency vs fresh | Latency vs archive |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2B | 131 | 130 | 2 | 2 | 3 | 12/12 | 12/12 |
| 4B | 185 | 188 | 3 | 4 | 4 | 11/12 | 12/12 |

Only the second 4B first-token median at 512 tokens missed the fresh
latency target (84.7198 vs 84.4745 ms). Both models passed every
decode check. MuxRT choices and scores repeated in both directions.
The new peer changed scores on two questions per size. The [2B](2/changes.json)
and [4B](4/changes.json) comparisons with the previous build also show
11 and one changed choices respectively. Both the [fresh](fresh.json)
and [archived](archive.json) comparisons fail answer retention.

## Protocol

The [pinned client](../direct-2b-4b/client.sha256) ran each service
separately to fit 4B in memory. We ran the peer first for both sizes,
then MuxRT, one resident model at a time. Each process completed 30
timing requests, 384 questions forward and reverse, and 30 more timing
requests. Each timing round has two warmups and eight measurements per
length. The first token includes service overhead. Decode covers the
following 15 tokens. The client checks greedy choices and sampling
clamps. Both services used BF16 weights and KV, FP32 recurrent state,
a single session, 1024 context, no pruning, speculation or prefix reuse.

We used the original [preparation settings](../direct-2b-4b/method.md)
with Ignition b55f58a3, recipe 00a856a and the BF16 page and query
changes. We bound the two local checkpoint directories to their declared
qwen35_dense entries before export. The recipe used top_k 1, minimum
top_k 1, top_p 1 and zero presence penalty. Preparation used Torch
2.14.1+cu132, TorchVision 0.29.1+cu132, Transformers 5.23.0 and the
FlashInfer 0.7.6.post1 package with b12x, device constants and sampling
sources from 1d45cfcf. Some supporting libraries and headers came from
local caches. This was a local build, with no claim of exact compiler
environment reproduction. Each export used GPU 0, language model only,
512 prefill, concurrency one and two compilation workers.

All 25 and 33 exported weight files respectively matched the archived
SHA-256 digests. The service checked stored weights at startup.
The independent preparation and serving process can change outputs even
when those files match. This comparison does not isolate a single cause.
No model weights or signing credentials are included.

## Recheck

Run `bash recheck.sh` here to verify the pinned binaries' recorded
digests, model weight manifests, peer drift and both reports.
It exits 1 on the failed fresh comparison. To collect new data follow
the [benchmark instructions](../../../../../docs/benchmarks.md).
