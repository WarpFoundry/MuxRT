# Automatic Qwen3 reduction policy on RTX 5060 Ti

Commit 0604a4c3 ships a single qk-norm descriptor with automatic BF16
reduction selection. Both Qwen3-4B checkpoints were imported by the
same CLI and worker in the same installation. BF16 resolves to full
intermediate reductions and 36 cached gate layers (11,160 MiB resident).
NVFP4 retains the QKV and gate/up cache (5,589 MiB) and has no BF16
reduction override. The plugin makes the decision during inspection.
The CLI and scheduler receive the concrete worker options.

## Speed and output retention

The [single-request setup](../README.md) and mixed arrival fixtures
use the archived vLLM 0.35.0 controls on this GPU. Within each comparison
the model files, precision, KV dtype, page size, generation policy and
workload agree. Pruning, prefix reuse and speculative decoding are off.
The BF16 reference uses full reductions. Phase boundaries include
different host costs. These rates in tokens/s compare MuxRT with vLLM,
not the effect of changing the descriptor alone.

| Precision | Phase | MuxRT | vLLM | Gain |
|---|---|---:|---:|---:|
| BF16 | Single prefill | 5650.87 | 5127.85 | 10.20% |
| BF16 | Single decode | 53.78 | 48.34 | 11.25% |
| BF16 | Incoming prompt | 5176.71 | 4654.39 | 11.22% |
| BF16 | Ongoing decode | 47.92 | 42.19 | 13.58% |
| NVFP4 | Single prefill | 20784.78 | 15671.50 | 32.63% |
| NVFP4 | Single decode | 125.57 | 113.92 | 10.23% |
| NVFP4 | Incoming prompt | 19588.24 | 16718.04 | 17.17% |
| NVFP4 | Ongoing decode | 117.92 | 106.32 | 10.91% |

All 2,048 serial outputs per precision and all mixed **timing** tokens
matched the corresponding vLLM runs. Each of the 128 mixed **quality**
streams per precision also matched its previous precision-specific
MuxRT deployment. This preserves the [BF16 results](../post/README.md)
including the historical lookup/9 regression and the [NVFP4 results](../packed/README.md)
including six misses across vLLM configurations. This change brings
those paths into one installation. It does not repair the misses.

## Release check

The separate locally built Linux archive passed checksum verification.
The worker differed from the timing build in four bytes of the compiler
temporary source filename. Both had the same plugin descriptor. The
offline smoke test uses a temporary cache populated from local checkpoint
files. The CLI verifies each file against its installed recipe. With
only nvidia-smi, timeout, sh, awk and grep on PATH, both installed chat
recipes returned 5 for a request asking for 2 + 3. This exercises cached
use. It does not exercise a cold download. A separate inspection test
covers the smaller model, legacy descriptors, explicit full mode, invalid
policy and a stub library without the math-mode symbol.

## Replay

Use the CUDA 13 build environment and checkpoints from the parent setup.
Set SMALL to Qwen3-0.6B, RELEASE to the unpacked archive, and CLI to
the installed executable. Run each GPU process separately. The checker
validates the archived runs, including the original timed worker digest.

```sh
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
d=$(mktemp -d)
mkdir "$d/holdout"
python3 extensions/dense-cuda/tests/reduction_policy.py "$RELEASE/plugins/qk-norm" "$BF" "$FP" "$SMALL"
python3 extensions/dense-cuda/tests/paired_recipes.py "$RELEASE" "$BF" "$FP"
for mode in bf16 nvfp4; do
    model="$BF"
    if [ "$mode" = nvfp4 ]; then model="$FP"; fi
    python3 tests/plugins/native_grouped.py "$CLI" "$model"
    python3 "$T/prefill_slice.py" "$model" "$CLI" "$d/$mode-serial.json" --serial --slice-ms 0
    python3 "$T/prefill_slice.py" "$model" "$CLI" "$d/$mode-timing-final.json" --staggered --mixed --slice-ms 0
    python3 "$T/prefill_slice.py" "$model" "$CLI" "$d/$mode-quality-final.json" --staggered --mixed --slice-ms 0 --quality
    python3 "$T/prefill_slice.py" "$model" "$CLI" "$d/holdout/$mode-quality-final.json" --staggered --mixed --slice-ms 0 --holdout
done
python3 "$T/check_auto_reduction.py" "$BF" "$FP"
```
