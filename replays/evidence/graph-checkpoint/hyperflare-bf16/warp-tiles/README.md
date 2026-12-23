# Register reuse at the end of BF16 prefill

RTX 5060 Ti 16 GiB, December 23, 2026. We used the installed 0efcfcf2
host with the original Qwen3.5 checkpoints, full optional views, one
session and 1,024 context tokens. Each trial measured the first token
after clipping the same ten 512-token prompts at lengths 128 through
143. Each length has two warmups and eight measured requests per trial.

| Model | Previous MuxRT at 143 (ms) | Updated MuxRT at 143 (ms) | Reduction at 143 | Reduction across 134–143 |
|---|---:|---:|---:|---:|
| 0.8B | 16.56–16.64 | 12.27–12.92 | 24.1% | 4.7–24.1% |
| 2B | 39.78–40.36 | 28.24–28.30 | 29.5% | 12.8–29.5% |
| 4B | 102.53–102.68 | 71.54–71.56 | 30.3% | 11.9–30.3% |

The ranges in milliseconds span two medians. Percentages compare the
mean of the two medians for each worker before rounding. The order was
previous, updated, updated, previous. All 160 generated IDs and log
probabilities per size matched across four passes. Some unaffected
lengths regressed, including 128 tokens on 4B (28.17–28.23 ms before,
28.81–29.22 ms after). The new path starts at six leftover rows.
These figures compare two MuxRT builds on one machine.

## Reproduction

Use the [partial prefill procedure](../partial-prefill/) and the two
workers identified in binaries.sha256. For the updated worker run
`sh extensions/hybrid-cuda/build.sh OUTPUT` with CUDA 13 and cuBLAS
headers and default architecture settings. Replace the temporary
deployment's package/worker before starting each new process.
The compressed files hold four arrays in trial order. Run
`bash recheck.sh` here to verify response equality and print timings.

## Original timing panel and retention

Using the same worker with the [solo client](../direct-2b-4b/), we
replayed 30 requests, 384 questions forward and backward, then another
30 requests. IDs and log probabilities match [the earlier worker](../staged-residual/)
on all 828 responses per size. Against the archived rebuilt Hyperflare
deployments, 2B and 4B passed all 12 timing checks each at 16, 128 and
512 tokens. In this test the 4B 128-token medians were 28.23 and 28.35 ms.
No independent Hyperflare process ran during this experiment.

The sequential report still fails answer retention. MuxRT lost two
rebuilt reference answers on 2B and three on 4B. The recheck script
validates the saved failure as well as the timing sweep. A successful
recheck means the evidence reproduced, not that release gates passed.
