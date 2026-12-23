# Matrix accumulation for incomplete prefill tiles

On 24 December 2026 we ran the optional matrix-tail worker on an RTX 5060 Ti
16 GiB with Qwen3.5 BF16 weights and KV, context 1024, one session and
greedy top-1. Pruning, prefix reuse and speculation were disabled.
The comparisons use [archived Hyperflare 0.7.8](../rebuilt-cores/) data.
No peer was rerun. The panel has been used for development.

| Size | Correct / 384 | Losses vs rebuilt peer | Losses across both peer runs | 512 first (ms) | Next 15 (ms) |
|---|---:|---:|---:|---:|---:|
| 2B | 130 | 2 | 4 | 36.16–36.17 | 113.32–113.34 |
| 4B | 189 | 1 | 2 | 83.02–83.10 | 274.80–274.84 |

Each worker matched the [slow matrix experiment](../rank-reference/) on
every first-token answer and log probability. The standard 16, 128 and
512 token timing prompts use complete tiles. All 60 sequences and scores
per model matched the [default worker](../tied-allocation/). Both sizes
passed 12/12 timing comparisons against the rebuilt peer. The [verdict](sequential.json)
remains negative due to answer retention and peer score drift.
The 4B model gained four correct answers without losing an earlier MuxRT
success, but 2B lost four previously correct answers. This plan stays opt-in.

## First-token cost on 4B

Input lengths that end in partial tiles expose costs hidden by the aligned
panel. The optional plan was slower in both passes at every length from
129 through 143. Results below are ranges of two medians in milliseconds.

| Input tokens | Default | Matrix tails |
|---:|---:|---:|
| 128 | 28.81–29.08 | 28.25–28.98 |
| 129 | 41.15–41.51 | 74.97–75.72 |
| 136 | 50.97–50.97 | 75.60–75.61 |
| 143 | 72.05–72.66 | 78.42–78.42 |

Two of the 160 first-token IDs changed between plans, one at 131 tokens
and one at 139. Each worker repeated all IDs and scores. This sweep
compares MuxRT builds only and does not measure the peer.

## Scheduling checks

We ran each worker with two sessions on 0.8B, 2B and 4B. The fragment
test compared 16 requests per model and build against serial execution.
Each test recorded 866 prefill steps at batch width two. All 288 generated
tokens and log probabilities matched the corresponding serial references.
The default results also matched the [earlier captures](../two-sessions/).
This checks consistency within a build. Different plans can disagree.

## Reproduction

Use the installed a61f45d6 host. Build with CUDA 13, cuBLAS and
MUXRT_HYBRID_ARCH=sm_120. Pass --matrix-tails to extensions/hybrid-cuda/build.sh
for plan, omit it for default. Use a clean runtime cache and install the
chosen worker before each import. See [hashes](binaries.sha256).

* Run the [sequential client](../direct-2b-4b/prepare-client.sh) against
  each direct import. Use the same timing and question panels. Each
  timing round has two warmups and eight measured requests per length.
* For two sessions use extensions/hybrid-cuda/check-fragments.sh with
  the optional capture argument. Check the worker with check-tiles.cu.
* For the 4B length sweep use the [tail client](../partial-prefill/client.patch)
  applied to solo.go. Run default, plan, plan, default, each in a fresh
  deployment. Each length clips the ten 512-token prompts. Discard two
  warmups per length and take the median of the other eight requests.

Run `bash recheck.sh` here to verify the results and print sweep medians.
