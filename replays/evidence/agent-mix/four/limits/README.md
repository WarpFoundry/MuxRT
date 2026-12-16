# Installed four-session import

The limits-preview Linux archive ran the [four-way panel](../README.md)
on RTX 5060 Ti with the bundled plugin unchanged. Each import requested
four sessions and kept 1024 tokens per session. Within each precision,
the engines shared checkpoint files, input IDs, greedy sampling, BF16 KV
and 16-token pages. Pruning, prefix reuse and speculative decoding were
off. Each measurement covers 16 bursts after warmup.

| Precision | Engine | Prefill tokens/s | Decode tokens/s | Correct /64 |
| --- | --- | ---: | ---: | ---: |
| BF16 | Archived vLLM | 5686.82 | 186.41 | 54 |
| BF16 | MuxRT | 5824.07 | 194.28 | 56 |
| NVFP4 | Archived vLLM | 20666.20 | 462.72 | 30 |
| NVFP4 | MuxRT | 23837.07 | 484.51 | 31 |

Each native run reproduced all 4096 tokens from the earlier native
[BF16](../readout/README.md) or [NVFP4](../stripes/README.md) run and
retained every success of its selected archived vLLM 0.35.0 control.
These single runs check package behavior. They cannot establish a
speedup caused by changing the import CLI. Asynchronous NVFP4 losses
against other schedules remain open. The 4096-token capacity tests
are separate from these measurements.

From the repository root, set BF16 and FP4 to the local checkpoint
directories and CLI to the extracted muxrt executable. Check the
saved results and repeat each native measurement with

```sh
T=replays/benchmarks/native_stock
python "$T/check_import_limits.py" "$BF16" "$FP4"
for model in "$BF16" "$FP4"; do
    python "$T/prefill_slice.py" "$model" "$CLI" "$(basename "$model").json" \
        --four --quality-seed 408024 --slice-ms 0 --import-limits
done
```
