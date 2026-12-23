# Including the prefill remainder in one matrix product

On 24 December 2026 we tested the optional matrix-tail worker on an
RTX 5060 Ti 16 GiB. A projection with a complete 16-row tile and a
remainder used to read its weights twice. Full-reduction cuBLAS can
consume the original row count without extending the prompt. The packed
feed-forward projection now handles the same live rows as the other
projections. Short grants still use explicit fragments.

## First-token latency on 4B

The two passes per worker used fresh deployments in default, matrix,
matrix, default order. At each length we clipped the same ten 512-token
prompts, discarded two warmups and measured eight requests. Times below
are ranges of medians in milliseconds. Percent changes use the mean of
the two medians before rounding.

| Input tokens | MuxRT default | MuxRT matrix tails | Change |
|---|---:|---:|---:|
| 128 | 28.16–28.77 | 28.76–29.06 | +1.5% |
| 129 | 40.60–41.07 | 38.39–39.06 | −5.2% |
| 136 | 50.93–51.35 | 38.25–38.26 | −25.2% |
| 143 | 71.40–72.01 | 38.97–39.13 | −45.5% |

The matrix plan was faster at all 15 lengths from 129 through 143 in
both passes. It was slightly slower on average at 128, where both plans
already process complete tiles. Each plan reproduced all 160 first IDs
and scores of its own previous build in each pass. The two plans produced
different IDs for two prompts, at 131 and 139 tokens. These are comparisons
within MuxRT. No Hyperflare data was collected at the additional lengths.

## Verification

The GPU projection test compared 416 operations, including 320 checks
against a complete-tile product followed by separate tail rows. Results
were bitwise identical. This applies to the tested GPU and library.
The optional build also matched its earlier serial and concurrent captures
for 0.8B, 2B and 4B. All 48 fragmented requests reproduced the serial
IDs and log probabilities across three generated tokens each.

Using the same [sequential protocol](../matrix-tails/), both the 2B
and 4B runs reproduced the previous matrix plan's token IDs and log
probabilities on 828 requests each. These include 384 questions in
both orders and 60 generations. The [sequential verdict](sequential.json)
compares to the archived rebuilt Hyperflare worker. Both sizes passed
12 timing checks each on 16, 128 and 512 input tokens. We did not run
a new peer. There are still four historical losses on 2B and two on
4B. The matrix-tail plan stays optional.

## Reproduction

Follow the [previous build and client steps](../matrix-tails/) with
the a61f45d6 host, CUDA 13, SM120, cuBLAS and the original Qwen3.5
checkpoints. Use BF16 weights and KV, 1024 context, greedy top-1, full
views, no pruning, prefix reuse or draft. Use a single session except
for the two-session scheduling test. See [binary hashes](binaries.sha256).
Run the [projection test](../../../../../extensions/hybrid-cuda/README.md#projection-plans)
and check-fragments.sh for each matrix plan. Run `bash recheck.sh`
here to compare the recorded outputs and print the sweep medians.
