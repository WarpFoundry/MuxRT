# Combining prefill layouts with native graph replay

MuxRT 935adb44 and AxonMill 53916b3, CUDA 13, RTX 5060 Ti, single
BF16 session. Reuse the [step suite](../step-suite/) combined_graph plan
for each checkpoint. The two optional variants come from AxonMill
compete_plans.linear_backends on that plan with the updated base mapping.
Only the prefill provider bindings change. Shared uses one temporary
matrix with a 128-row threshold. Packed retains separate prefill weights.

Client medians in milliseconds show first ID / next 15 IDs. ONNX ran
native, shared, packed and Torch Export ran the reverse order. Each cell
pools eight samples per importer after warmup. Peak is the larger
sampled worker peak across imports in MiB.

| Workload | Plan | Peak | 16 | 128 | 512 |
|---|---|---:|---|---|---|
| SmolLM2 | native | 546 | 2.191 / 19.818 | 2.503 / 20.200 | 6.819 / 22.006 |
| SmolLM2 | shared | 558 | 2.198 / 19.889 | 2.608 / 20.195 | 6.063 / 22.007 |
| SmolLM2 | packed | 622 | 2.068 / 19.828 | 2.424 / 20.268 | 5.764 / 21.946 |
| Qwen3 | native | 1474 | 4.545 / 53.777 | 7.364 / 54.266 | 18.596 / 57.799 |
| Qwen3 | shared | 1486 | 4.567 / 53.774 | 6.724 / 54.281 | 18.061 / 57.779 |
| Qwen3 | packed | 1838 | 4.079 / 53.791 | 5.873 / 54.289 | 16.982 / 57.772 |

All 288 timed sequences agreed within their workload. Each provider
variant reproduced all 384 archived native answers on both imports of
each model. The weight audits verified 272 and 311 parameters respectively.
These are fixed-plan trials. No new external measurements or automatic
promotion. Both layouts exceed native peak, so the default peak check
still rejects them. The separate Qwen3 layout also exceeds the archived
vLLM peak of 1762 MiB.

## Reproduction

Run `python3 -B replays/evidence/graph-checkpoint/graph-prefill/recheck.py`
to verify the archived comparison. For fresh runs, use the 640-position
checkpoint exports, decompress the corresponding plan for each model
and variant and use `muxrt import --graph` with `--batch-size 1 --plan`
on each export. Set direct_stream to 16 turns with inherited placement.
Use `audit-decoder-v1` with both folders and the original checkpoint.
Run [replay.py](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/graph-checkpoint/phase-layouts/replay.py) with host, checkpoint,
folder prefix, report path and the three names in ONNX order. Run
[quality.py](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/graph-checkpoint/phase-layouts/quality.py) with step-suite as the reference
directory and each provider pair as the body in a separate working tree.
