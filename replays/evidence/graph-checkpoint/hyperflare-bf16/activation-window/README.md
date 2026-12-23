# Where the worker keeps intermediate activations in L2

On 24 December 2026 we tested four placements of the same 20 MiB
persisting L2 window on an RTX 5060 Ti 16 GiB. Only the 4B 512-token
case in this panel exceeded the 32 MiB L2 threshold. Each placement
had a separate captured CUDA graph. The selected placement starts
after the three hidden buffers, at the space shared by mixer and
feed-forward temporaries. No new storage or extra kernel is required.

## Paired Qwen3.5-4B results

| Position | Device ms | Device change ms | Faster / 64 | Client TTFT ms | TTFT change ms | Faster / 112 |
|---|---:|---:|---:|---:|---:|---:|
| 0 · Arena start | 84.947 | — | — | 85.847 | — | — |
| 1 · Shared temporaries | 84.552 | −0.407 | 63 | 85.408 | −0.442 | 109 |
| 2 · After one scan buffer | 84.716 | −0.258 | 62 | 85.538 | −0.329 | 99 |
| 3 · Arena end | 84.853 | −0.151 | 58 | 85.711 | −0.183 | 83 |

For each of ten frozen prompts we ran positions 0, 1, 2, 3 and
then 3, 2, 1, 0 in the same process. We dropped the first two prompts
in each round, leaving 16 pairs per round. Device time includes greedy
selection and uses four rounds. The loopback client measured first-token
arrival in seven separate rounds. Both requested a single token. Each
change is the median of paired differences against position 0. Every
group of eight repeated its ID and log probability.

## Ordinary build

We ran the default multi-architecture worker in a fresh process per
size, with one 1,024-token session, full optional views, BF16 weights
and KV, FP32 recurrence, greedy top-1 and no prefix caching, draft
model or pruning. Each size used the same 30 prompts as the
[previous graph run](../causal-first-window/), with 16 generated IDs.
All 960 IDs and log probabilities matched. The 512-token first-token
medians after two warmups were 36.533 ms on 2B and 83.330 ms on 4B.
These numbers come from separate processes and are not paired with
the table above. No fresh Hyperflare service was measured.

## Separate workspace experiment

We also tested giving cuBLAS 4 MiB of workspace with full reductions
on both builds. The paired worker alternated two handles with separate
graph keys in order A, B, B, A. Device medians used 64 pairs per cell
after warmup. Paired differences at 16, 128 and 512 input tokens were
all within 0.006 ms of zero. The 512-token change on 4B was +0.004 ms.
We kept the default zero workspace.

## Reproduce

Run `bash recheck.sh | diff - results.jsonl` here with pipefail enabled.
The scripts check sample counts, repeated predictions, timings and the
previous multi-token outputs. Use CUDA 13 with cuBLAS and copies of
the 5ea78f6a runtime. Build from MuxRT 4c51f3ea for experiments,
applying each patch to a separate clean checkout before running
`bash extensions/hybrid-cuda/build.sh RUNTIME/plugins`. The
[worker digests](workers.sha256) correspond to these configurations.

* alt uses single.diff and the default architectures for quality checks.
* paired uses pair.diff with MUXRT_HYBRID_ARCH=sm_120 for bench.sh.
* l2 uses window.diff with MUXRT_HYBRID_ARCH=sm_120 for window.sh
  and the paired loopback client.
* production uses the unpatched worker in the commit containing this
  report, with default architectures and the standard speed client.

Use the frozen Torch Export directories described in
[paired-ranks](../paired-ranks/) and the same question files.
Run `bash bench.sh HOST CHECKPOINT SAMPLES >SIZE.time.gz` for 2B and
4B, and `bash window.sh HOST CHECKPOINT SAMPLES >4.window.gz` on 4B.
SAMPLES is the hyperflare-baseline samples.json. Follow the
[loopback procedure](../causal-first-window/) with patch/paired.diff
applied to solo.go for the four-position client. Compress its JSON
using gzip -n. Use the ordinary speed client once for each size.

For the full question regression run
`bash quality.sh HOST CHECKPOINT PANELS SIZE` with each of alt and
production for both sizes. These runs use the same frozen Torch Export
files as the time trials. The 768 question IDs, predictions and log
probabilities per size matched the archived paired-ranks outputs byte
for byte. This checks that existing misses persist. It does not
establish accuracy parity or repeat the independent ONNX installation.
