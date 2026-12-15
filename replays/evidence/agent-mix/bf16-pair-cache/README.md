# Optional BF16 weight cache for paired Qwen3-4B decode

This run used one RTX 5060 Ti and the rc37 host with the worker from
4150d477. Both MuxRT and vLLM 0.35.0 timed three fresh passes over 16
prompts, submitted in pairs after warmup. Timings are successive runs
on the same card. No engines shared the device during a measurement.

Both used the original BF16 files and the same token IDs, greedy decoding,
no pruning, no speculation, prefix reuse off, BF16 KV, 16-token blocks
and a 1024-token context. The [mixed-length setup](../length-pairs/README.md)
reserves 291 MiB for vLLM to match 128 writable pages. The other KV
allocations are 288 MiB. Each request emits 64 tokens including forced
continuations after EOS. Prefill includes the first emitted token.
Decode counts the remaining 63 tokens. All rates are median tokens/s.

| Panel | MuxRT prefill | vLLM prefill | Gain | MuxRT decode | vLLM decode | Gain | Wall throughput gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chat | 5515.48 | 5435.62 | +1.47% | 105.80 | 96.41 | +9.74% | +9.27% |
| Mixed lengths | 6012.13 | 5872.85 | +2.37% | 104.83 | 95.25 | +10.05% | +9.23% |

The [previous uncached worker](../decode-pages/README.md) measured
96.63 and 95.67 decode tokens/s. The extra weight layout targets paired
decode. Ordinary prefill still uses cuBLAS. Gains over vLLM include the
rest of the engine and do not isolate the contribution of one kernel.

All 6,144 timed token IDs match across engines. Separate fresh native
quality passes matched the [archived FlashInfer controls](../recipe-pairs/README.md)
on all 384 first-token answers (137 correct) and all 32 forced
short-answer sequences (28 correct). This covers a finite set of prompts
and one GPU. Exact weight reconstruction alone cannot guarantee that a
different GEMM implementation will use the same accumulation order.

## Memory and reproduction

The [opt-in descriptor](plugin.json) caches 36 gate/up matrices while
retaining all original weights. Each additional layer requires
75,489,280 bytes. The device reservation rises from 8,701 to 11,293 MiB
for this model. The user must budget the extra VRAM before comparing
mixed-model capacity. Single-row decode gains no benefit. The default
profile omits the cache and the NVFP4 reservation stays at 4,462 MiB.

Follow the [build and import instructions](../../../../extensions/dense-cuda/README.md#optional-paired-bf16-projection-cache).
Use phase_bench.py with `--pairs --audit-config --repeats 3` and add
`--pair-panel lengths.json` for mixed lengths. The reference uses
`--vllm-block-size 16 --vllm-bf16-reduction observe --vllm-dtype bfloat16`
and `--vllm-kv-mib 288` or `291` as above. The checker verifies file
hashes, device identity, vLLM settings, worker hash, widths, tokens and
quality against the frozen panels. Native timing files omit instance
lifecycle metadata containing the device UUID.

```sh
python replays/benchmarks/native_stock/check_pair_cache.py "$BF" plain.json
```
