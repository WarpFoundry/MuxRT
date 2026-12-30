# Expert output rounding on Qwen4 FP4 Local

Keep the original path. Rounding both branches recovered three of the four
short baseline misses but lost 21 previously correct answers elsewhere.
Each row covers the same 384 development questions on one RTX 5060 Ti.
The last column counts questions missed by MuxRT that both independent
[Flare passes](../gb206-replay/) answered correctly.

| Mode | Correct | Changed answers | Lost | Gained | Missed vs both |
|---|---:|---:|---:|---:|---:|
| Control | 245 | 0 | 0 | 0 | 9 |
| Routed | 235 | 43 | 19 | 9 | 11 |
| Shared | 237 | 42 | 19 | 11 | 14 |
| Both | 237 | 47 | 21 | 13 | 12 |

## What changes

The [previous trial](../precision-boundaries/) changed several operations
together. Here each prompt runs four times in the same native process.
All modes use the existing normalized routing weights, ordering, FP32
vocabulary scores and [preload plan](../dynamic-preload/preload.json).
The patch changes only the final combination of experts at each layer.

* Routed rounds each expert result and each weighted product to BF16.
  The sum accumulates in FP32 in rank order and rounds once to BF16.
* Shared rounds the sigmoid gain, shared projection and their product to
  BF16 before adding the routed sum.
* Both enables the two changes together. Control uses the existing FP32
  fused multiply-adds.

The [W4A16 configuration](https://github.com/local-inference-lab/flashinfer/blob/f7d94d256ffcce886995a69cebf6f21635c48b4e/flashinfer/experimental/b12x/moe/_shared/kernels/w4a16/kernel/config.py#L254-L261)
describes a default BF16 product path and an optional FP32 combine.
The [shared expert](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/hyperflare_recipes/recipes/qwen38/moe.py#L347-L350)
multiplies by a sigmoid before combining. These sources motivate the
tests. They cannot establish the flags, scale placement or accumulation
order of the independent binary.

## Verification

Run `bash check.sh` for the archived results. It joins by ordered ID,
checks the control winners and rejects corrupted rows. The report counts
losses and gains relative to control. It also tracks the four short
questions (at most 128 tokens) that Flare answered correctly twice and
control missed. Rank starts at one and breaks ties by lower token ID.
Gap is the maximum logit minus the expected token's logit.

For a GPU rerun on SM120 use `bash replay.sh CHECKPOINT LAYOUT PLUGIN.json DEVELOPMENT.json`
with the same inputs as the [vocabulary test](../vocabulary-rounding/).
Use a clean checkout of the source revision in the script for native
headers. The script requires the pinned panel, descriptor and original
model hashes. It verifies both raw streams before deleting temporary
files. The control digest matches all 95,354,880 FP32 values from the
earlier run. No holdout questions or service timings enter this report.
