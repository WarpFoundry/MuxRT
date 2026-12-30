# Qwen4 vocabulary projection precision

Keep the current worker. None of the five alternatives preserved every
previously correct answer on the 384 development questions. Even allowing
any tie policy, each alternative still missed at least eight answers
correct in both [independent Flare passes](../gb206-replay/). The holdout
was left out of this investigation.

## Evidence for the comparison

The [Flare trace](../reference-lengths/) of four short questions has one
15,520-block MXFP8MultiRowTCGemvKernel launch per request, with 256 threads
per block. Its name includes BF16 input and output pointers.
The [FlashInfer implementation at f7d94d25](https://github.com/local-inference-lab/flashinfer/blob/f7d94d25/flashinfer/experimental/b12x/gemm/blockscaled/_mxfp8_tc_gemv.py#L611)
uses BF16 activations with packed MXFP8 weights and writes BF16 results.
At 16 output channels per block the grid spans the 248,320-token vocabulary.
The [decoder at 00a856a](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/hyperflare_recipes/recipes/qwen38/decoder.py#L304-L309)
allocates BF16 buffers for both the final hidden row and the logits.
These observations support a precision experiment. They do not identify
every operand address or reproduce Tensor Core accumulation order.

MuxRT's installed plan already uses BF16 inputs for routed experts. The
vocabulary head and shared expert use separate MXFP8 projections. The
baseline rounds their input in groups of 32 and returns FP32 logits.
All variants read the same weight bytes, block scales and global gains.

## Frozen development answers

| Input change | Final write | Correct | Changed | Lost / gained | Ties for first | Missed despite two correct Flare answers |
|---|---|---:|---:|---:|---:|---:|
| Baseline | FP32 | 245 | 0 | 0 / 0 | 0 | 9 |
| Baseline | BF16 | 246 | 8 | 2 / 3 | 14 | 9 |
| BF16 head | FP32 | 246 | 4 | 1 / 2 | 0 | 9 |
| BF16 head | BF16 | 244 | 8 | 3 / 2 | 7 | 10 |
| BF16 head and final shared expert | FP32 | 245 | 6 | 2 / 2 | 0 | 9 |
| BF16 head and final shared expert | BF16 | 244 | 9 | 3 / 2 | 14 | 11 |

Each input policy ran the native CUDA stream harness once. The output
experiment applies round-to-nearest-even to every FP32 vocabulary entry
on the host, using the CUDA BF16 conversion. The first maximum in ascending
token order wins. Reusing the same row isolates the final write and is valid
only for this one-token test. This makes no claim about decode performance.

For 2464 the direct BF16 head recovered token 38 before the final cast.
BF16 output tied it with token 32, which wins by index. For 852 the
direct head changed the winner from correct token 35 to token 40 with
a gap of 0.07777 before rounding and 0.125 after. Both questions were
correct in both Flare passes. On 203 and 8381, the correct token stayed
strictly below the maximum in all six cases. Changing the tie rule alone
cannot resolve these differences.

## Reproduction

Run `bash check.sh` here to regenerate the table data from the
compressed per-question summaries, reject a missing maximum and check
the earlier CUPTI kernel names. The native captures use 778c72e9 on
an RTX 5060 Ti and the [preload descriptor](../preloaded-pairs/).
The two patches apply independently to the same clean source. The
terminal patch extends the BF16 head trial to gate, up and down projections
of the last shared expert, which always receives one row on readout.

To regenerate the complete vocabulary, set CUDA_HOME and make nlohmann
JSON headers visible to the compilers. Use the installed package descriptor
after import, the pinned layout and the frozen development panel.

```sh
bash replay.sh "$CHECKPOINT" "$LAYOUT" "$DEPLOYMENT/package/plugin.json" "$QUESTIONS"
```

This checks the full FP32 stream digests and summaries and removes temporary
vectors on exit. Each stream covers 95,354,880 scores. All original shards
and configuration files passed manifest verification before and after
the trials. The archived patches are diagnostic only.
