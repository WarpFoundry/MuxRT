# Integrated full-window BF16 worker

On a single RTX 5060 Ti the dense CUDA plugin selected a 1024-token
window for the tied Qwen3-4B checkpoint when cuBLAS 13 was visible.
The 4 MiB matrix workspace comes from the fixed device pool. The
declared resident budget is 8702 MiB. Without the optional library
the same binary inspected the model as 256-token turns, 8785 MiB.
Both plans have two 1024-token sessions. The legacy plan uses FP32
KV and is excluded from the comparison. Qwen3-0.6B and the existing
4B W8 checkpoint returned identical inspection results in both environments.

## Client regression

The integrated worker ran under the rc29 CLI. Two warm trials reused
the client protocol and the [default vLLM archive](../joint-client/README.md).
The external timings are from the earlier alternating comparison.
The native trials here ran in one process. Rates estimate prompt and
decode separately from one- and 64-token client calls. Prompt includes
first-token selection. Maximum sampled native residency was 8526 MiB.

| Engine | Prompt tok/s | Decode tok/s | End to end tok/s |
|---|---:|---:|---:|
| Integrated | 4253.64 | 50.18 | 49.65 |
| Default vLLM | 4069.73 | 48.63 | 48.10 |

The two trials reproduced the earlier full-window worker's 16 sequences.
Five of those sequences differ from vLLM during decode. Test coverage
is one outstanding greedy request on short prompts. Higher concurrency
and general long-form accuracy remain unverified.

## Reproduction

Set BIN to the native-chat CLI, BF16 to Qwen3-4B and OUT to a fresh
absolute directory. Use the four original files in PANELS, the
layer-trace output directory in THIRD and the joint-client output
directory in FOURTH. Make cuBLAS 13 available through the loader.
Use MUXRT_CUBLAS_ROOT if the SDK headers are separate from CUDA_HOME.
The checker reads the frozen binary digest and sibling references.

```sh
z=replays/evidence/agent-mix/full-window
bash "$z/replay.sh"
python3 replays/benchmarks/native_stock/check_full_window.py "$z"
python3 -m tests.plugins.native_paged_attention
```

## Release checks

The 3072 choice responses (1536 distinct questions, two formats)
matched default vLLM. All 32 additional 64-token outputs reproduced
the previous native worker. Its scored answers match vLLM, 28/32
correct. The checker verifies every generated token against the
archived native sequences.

The local rc30 package passed the distribution smoke test with
LD_LIBRARY_PATH unset. The benchmark and packaged workers have the
same stripped SHA-256
`cbde7ce3d1a27409b2496671048d8f16077baf7741883d0f8508514dc13a6a9f`.
The difference in their unstripped files was an nvcc temporary filename.
Packaged chat returned 5 for 2 + 3 with and without cuBLAS on Qwen3-4B.
Qwen3-0.6B returned Paris for the capital of France without cuBLAS.
