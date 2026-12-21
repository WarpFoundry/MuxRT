# Decode payload and session cache screen

MuxRT a74312e4 with ar-FnxaNddp host, AxonMill da2800c, RTX 5060 Ti,
BF16. Both plans and the control worker match the [external suite](../composed-suite/).
The device reports 32 MiB L2, up to 20 MiB persistence and a 128 MiB
stream window. The experimental worker applies a full hit ratio to
sessions within the stream limit while capping the persistence reservation
at the device limit. This allows short active histories in a larger
session to use the hint. SmolLM2 already fits and serves as a control.

| Workload | Input | Next 15 control / trial ms | Projection GB/s | Relative to scan | Mean KV MiB per step |
|---|---:|---|---:|---:|---:|
| SmolLM2 | 16 | 19.887 / 19.874 | 202.87 | 47.8% | 0.53 |
| SmolLM2 | 128 | 20.294 / 20.259 | 198.79 | 46.9% | 2.99 |
| SmolLM2 | 512 | 22.072 / 22.060 | 182.78 | 43.1% | 11.43 |
| Qwen3 | 16 | 53.777 / 53.182 | 332.48 | 77.9% | 2.62 |
| Qwen3 | 128 | 54.314 / 53.837 | 329.19 | 77.1% | 14.88 |
| Qwen3 | 512 | 57.863 / 57.820 | 309.00 | 72.4% | 56.88 |

Projection GB/s divides each graph's logical BF16 linear weight bytes
by control client time per decode step. Count each matrix once per use,
including the output projection. KV payload assumes one logical read of
each key and value at positions input+1 through input+15. Neither
estimate measures physical DRAM traffic. Cache reuse, repeated loads,
other computation and client overhead all affect this comparison.
The independent contiguous GPU scan measured 424.29 and 426.77 GB/s
for 268959744 and 1191968768 bytes respectively. These are reference
rates. The difference from inference time cannot be attributed to idle
GPU time. The smaller graph spends proportionally more time outside an
idealized linear scan, so a common percentage target for bandwidth alone
would obscure differences in the workloads.

All 384 measured sequences matched within each workload and worker
peak memory stayed level. The candidate shortened Qwen3 decode by about
1% at 16 and 128. Some first-token timings regressed and there was no
consistent 512-token gain across launch orders. Keep the original policy.
No external engines or task quality panels were rerun.

## Replay

Run from MuxRT with the standalone AxonMill decoder optimizer.

```sh
D=replays/evidence/graph-checkpoint/decode-traffic
python3 -B "$D/recheck.py"
rc=0
"$OPTIMIZER" screen-workers-v1 \
  --pair "$D/smol-forward.json.gz" "$D/smol-reverse.json.gz" \
  --pair "$D/qwen-forward.json.gz" "$D/qwen-reverse.json.gz" > replay.json || rc=$?
test "$rc" = 1 && cmp replay.json "$D/screen.json"
```

For fresh measurements, follow the [session cache procedure](../session-cache/)
using composed-suite trials.json.gz and the combined_graph plan for each
checkpoint. Apply window.patch.gz to a disposable source tree for the
candidate only. Both workers use sm_120. Run ONNX in ABBA order then
Torch Export with swapped worker roles. Compile device.cu and read.cu
with nvcc -O3 -arch=sm_120. Run device with no inputs and read with
the byte count above for each workload. The scan performs 100 warmup
passes followed by 21 samples of 15 passes each using CUDA events.
