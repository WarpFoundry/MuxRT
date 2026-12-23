# Crediting lossless vocabulary storage in layer budgets

On 24 December 2026 we used one RTX 5060 Ti, direct Qwen3.5 BF16 imports,
1024 context, one session and greedy top-1. The worker already stored
one compressed vocabulary. SM120 offers now subtract those savings in
whole MiB. Import scans the vocabulary once more. Cold startup was not timed.

We ran the same worker under the base cap and then one MiB above it.
Previously both caps selected the base. Physical memory grew by more
than one MiB because the base already reserved room for raw storage.

## Budget and observed usage

Each pair shows the base followed by the first optional layout.
Times are medians in ms for 512 input tokens across two rounds.

| Qwen3.5 | Pool cap (MiB) | Projection matrices cached | Peak (MiB) | First token | Next 15 tokens |
|---|---:|---:|---:|---:|---:|
| 0.8B | 1954 → 1955 | 0 → 12 | 1520 → 1616 | 15.75–15.79 → 15.78–16.53 | 56.95–56.96 → 56.10–56.20 |
| 2B | 4112 → 4113 | 0 → 8 | 3568 → 3728 | 36.40–36.78 → 36.01–36.61 | 134.23–134.42 → 132.63–132.76 |
| 4B | 8626 → 8627 | 0 → 5 | 8018 → 8210 | 83.25–83.73 → 83.17–83.34 | 331.52–331.63 → 330.02–330.17 |

All 360 timing responses matched the earlier worker in token IDs and
log probabilities. The runs were sequential, so the small decode gains
may include run order effects. First-token latency increased in the
first 0.8B round. See [memory samples](memory.tsv) for counts per run.


## Compact feed-forward trial

A separate [experiment](compact.patch.gz) expanded losslessly encoded
feed-forward matrices into shared scratch for prefill. Decode read the
encoded weights directly. The 4B worker peaked at 7,096 MiB across
2,951 samples. At 512 inputs, first-token medians were 103.53 and
103.79 ms versus 84.83 and 84.47 ms in the [archived Hyperflare test](../rebuilt-cores/).
Decode took 292.26 and 293.74 ms versus 313.08 and 312.98 ms.
The prefill regression rules out this prototype. It assumes compressible,
aligned matrices and retains the original base reservation. We did not
establish simultaneous fit with the peer.

## Reproduction

Run `bash recheck.sh` here to compare IDs and log probabilities with
the [previous native run](../tied-allocation/). The compact run also
checks all 384 questions in both orders. Timings appear in milliseconds,
ordered by 16, 128 and 512 input tokens. Each round uses two warmups
and eight measurements per length. No peer timing was refreshed.

Use the installed a61f45d6 host with the standard hybrid worker built
with CUDA 13 and cuBLAS. Install before import. Use base-budget.sh, then
increase the pool cap by one MiB for the second run. Use the [sequential
client](../direct-2b-4b/prepare-client.sh) with the question loops omitted
for these two timing-only runs. Sample the active worker with nvidia-smi
every 30 ms. For the compact trial apply the patch to 956ee1b8, build
for sm_120, replace the worker after import and run the complete
sequential client at the base cap.
