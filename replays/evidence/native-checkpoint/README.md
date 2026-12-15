# Stock checkpoint acceptance on 2026-12-15

Linux x86-64, NVIDIA RTX 5060 Ti 16 GiB, driver 595.112.07, CUDA 13 compiler,
Rust 1.88, release build. No external inference runtime or conversion step.
The local Linux preview archive was 5,000,953 bytes excluding model data.
The tag workflow builds its own archive with the configured container.
No GitHub release was published by this test.

* An empty cache fetched the three pinned Qwen3-0.6B files from the ModelScope
  source. The weights matched SHA-256
  `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`.
  The default Hugging Face route was slow on this network and was stopped
  before the weight transfer completed. Both routes use the same digests.
* The extracted archive ran outside the checkout with Landlock permitting
  executable files only in the archive, private cache, individual system
  utilities and required libraries. Negative controls denied execution of
  Python and curl. A single offline instance answered the France and China
  capital prompts with `Paris` and `北京`.
* Standalone SDK chat loaded original Qwen3-0.6B, three-shard Qwen3-4B and
  SmolLM2-135M-Instruct. The packaged smoke test removed a profile and
  verified that the unsupported model failed before loading. The Rust suite
  passed 353 tests including three adapter tests and a cache reuse test. The SDK without default
  features excluded tokenizers, dispatch and the batch selector.
* For input `[9707,11,1879,358,646,1520]` the [CPU check](../../../extensions/dense-cuda/README.md#verification)
  matched the following CUDA output IDs exactly.

| Checkpoint | Greedy output |
|---|---|
| Qwen3-0.6B | 264, 2025, 429, 646, 387, 1483, 311, 11625 |
| Qwen3-4B | 0, 358, 646, 1520, 0, 358, 646, 1520 |
| SmolLM2-135M-Instruct | 30, 824, 31, 34, 32, 33, 40, 31 |

## Qwen3-4B historical comparison

Use the [preserved autoregressive inputs](../dflash-decode/qwen3-4b/ar.jsonl.gz).
No draft model is needed. Run from the repository root with APP pointing
to the unpacked archive. Supply a new output directory.

```sh
replays/integration/native_checkpoint.sh "$APP" ~/models/Qwen3-4B ./runs-stock
```

All 16 requests produced identical 64-token continuations with one and two
sessions. The measured maximum batch widths were one and two respectively.
The [first differing index](comparison.json) compares against the historical
implementation, with zero-based positions and null for a full match. Seven
of 16 matched it for all 64 tokens. All matched through the first 12 tokens.
This does not establish numerical equivalence with the historical backend.

On the earliest divergence, CMRC2018/TRAIN_1604_QUERY_0, the serial FP64
oracle processed the full 207-token input. Its first 14 tokens matched the
new CUDA worker, including token 104688 at index 12 where the old run chose
334. This check covers one divergence. It does not determine the cause of
all nine or measure general model quality.

## Offline reproduction

On an idle test GPU, use a dedicated cache and a system with util-linux
Landlock support. The harness requires Python and curl to be installed
as negative controls. It checks that the restricted process cannot execute
either one. The unpacked archive needs neither tool for cached inference.
It also checks that a second invocation reuses the first installation.

```sh
cache=$(mktemp -d "$HOME/.cache/muxrt-check.XXXXXXXX")
XDG_CACHE_HOME="$cache" MUXRT_MODEL_SOURCE=modelscope "$APP/bin/muxrt" chat @default '你好' 8
replays/integration/native_offline.sh "$APP" "$cache"
```
