# One host upload for decode inputs

The private worker replaces three host-to-device copies with a single
copy of token IDs, positions and flattened page IDs. It reuses space
in the existing token allocation. For each captured graph the width
is constant, keeping both device offsets fixed as the page count
changes. The host creates a temporary packet on each step.

Use the [four-way panel](../README.md) and the current paired readout
as the old worker. Alternate old, new, new, old in separate processes
on the RTX 5060 Ti. Each replay includes 16 bursts, 1008 width-four
decode steps and 4096 generated tokens. The audit checks every token
and the original deployment metadata. The comparison covers only
this panel and the 1024-token deployment.

| Precision | Order | Old decode tok/s | New decode tok/s | Change |
| --- | --- | ---: | ---: | ---: |
| NVFP4 | Old first | 472.426 | 472.686 | +0.055% |
| NVFP4 | New first | 472.500 | 472.305 | -0.041% |
| BF16 | Old first | 193.651 | 193.849 | +0.102% |
| BF16 | New first | 193.838 | 194.173 | +0.173% |

All eight replays retained the production tokens. The small BF16
deltas and inconsistent NVFP4 direction give insufficient evidence
to justify the additional packing path. Keep the existing worker.
These comparisons measure MuxRT variants only.

## Replay

Use the local four-slot CLI with the paired readout. The build applies
a version-checked patch to a temporary header only. Run with the same
CUDA toolchain as the other native experiments. For the offline audit
place gzip copies of the generated JSON files in this directory in a
scratch checkout. The archived worker digest pins this build.

```sh
T=replays/benchmarks/native_stock
python "$T/four_packet.py" "$FP" "$BF" --build "$CLI" "$FRESH_DIRECTORY"
python "$T/four_packet.py" "$FP" "$BF"
```
