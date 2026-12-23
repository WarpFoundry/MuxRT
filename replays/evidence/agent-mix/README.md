# Four-model CUDA replay

Measured on 2026-12-15 with a 16 GiB RTX 5060 Ti. The candidate uses
the 0.2.0-rc3 controller and plugins with SD 1.5 rebuilt at dc6a4d63.
The comparison harness was e8c8b9bb. Both arms use identical worker and
controller hashes. Four independent MuxRT controllers provide an internal
control for scheduling. This measurement does not qualify the external
vLLM, faster-whisper or SGLang comparisons.

## Stress run

Five 6 s cycles per mode, 165 validated completions per mode. Latency
runs from planned arrival to receipt of the complete reply, including
any delay sending it. P99 uses nearest rank. Only speech has 100 samples.
For the other roles the reported value is the maximum. Warm-up includes
one job per model and is excluded from timing. Each mode drains before
the next one begins. Peak GPU memory sums NVML compute process readings
for the service process groups roughly every 20 ms including startup.
It is a run-wide sample and can miss brief peaks.

| Mode | Speech ms | Decision ms | Chat ms | Image ms | Validated req/s |
|---|---:|---:|---:|---:|---:|
| Independent | 130.0 | 264.6 | 3921.3 | 7145.5 | 5.309 |
| Equal | 4264.6 | 1679.1 | 4832.5 | 3803.7 | 5.510 |
| Priority | 237.5 | 356.4 | 10218.2 | 5157.0 | 5.510 |
| Sliced | 47.5 | 71.7 | 2320.7 | 11732.1 | 5.009 |
| Grouped | 73.8 | 95.2 | 4269.8 | 5756.0 | 5.441 |

The [control](control.json.gz) and [shared run](comparison.json.gz)
both peaked at 14,506 MiB. Grouping reduced speech P99 by 43.2%,
increased maximum chat latency by 8.9% and improved completion rate by
2.5% over the control. Per-block execution delivered the lowest speech
P99 but the slowest image took more than a cycle to finish. The default
remains unchanged.

Each cycle schedules an SD 1.5 image at 0 ms, Qwen3-4B at 100 and 3100 ms,
ten SmolLM2-135M-Instruct decisions from 375 ms every 600 ms, and
Whisper-tiny from 225 ms every 300 ms. Equal keeps all priorities at zero.
Priority gives speech 4 and decisions 2. Sliced adds a yield at each
SD block. Grouped uses the same priorities with a 50 ms target checked
after each block. The request count divided by last completion time
measures this schedule's completion rate. It does not estimate saturation
throughput. A single ordered run cannot establish repeatability.

The [regular run](regular.json.gz) uses speech every 3 s over three
cycles. Maximum speech latency was 60.6 ms grouped and 106.2 ms with
priority alone. Maximum image latency rose from 3.88 to 5.29 s.

## Correctness and reproduction

The replay compares 64 and 8 generated tokens against the corresponding
isolated [text runs](../native-multi), checks zero transcript word errors
and no truncation, and matches the first [image fixture](../sd15)
by decoded RGB SHA-256. The earlier three-image [plain](plain.json.gz)
and [one-block](cooperative.json.gz) runs at d16b3664 agree with all
three RGB hashes in [quality.json](../sd15/quality.json). Only the first
image was tested under grouping. The same short JFK recording repeats
throughout and has SHA-256
`59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e`.

Run from the repository root. Use an unpacked CUDA build containing
the SD plugin above, a new deployment directory on disk, and the
checkpoint directories named in [the runner](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/agent_mix.py).
The fixture generator uses PyTorch and Diffusers offline. The replay client
uses Python, NumPy and tokenizers. The runtime uses native workers.

```bash
T=replays/benchmarks/native_stock
D=replays/evidence/agent-mix
python3 "$T/check_agent_mix.py" "$D/control.json.gz" "$D/comparison.json.gz"

python3 "$T/sd15_reference.py" "$MODELS/stable-diffusion-v1-5" "$REF"
run_mix() {
  python3 "$T/agent_mix.py" "$ARCHIVE/bin/muxrt" "$MODELS" "$JFK" "$REF" "$DEPLOY" "$@"
}
run_mix control.json --stress --cycles 5 --independent --modes equal
run_mix comparison.json --reuse --stress --cycles 5 --modes equal priority sliced grouped
run_mix regular.json --reuse --cycles 3 --modes grouped priority
python3 "$T/check_agent_mix.py" control.json comparison.json
```

## Fixed memory at activation

An additional one-cycle run inspected the service's stored activation
receipts after warm-up in [shared](grants.json.gz) and
[independent](grants-control.json.gz) configurations. Reproduce with the
same commands using one cycle, without `--stress`, and only `grouped` for
the shared arm. Values below are MiB from the shared deployment.

| Worker | Granted peak | CUDA pool backing | Live at activation | Unused backing |
|---|---:|---:|---:|---:|
| Qwen3-4B | 9033 | 8704 | 8335.8 | 368.2 |
| SmolLM2 | 1131 | 800 | 361.0 | 439.0 |
| SD 1.5 | 4368 | 4032 | 3571.1 | 460.9 |
| Whisper | 784 | 448 | 127.4 | 320.6 |

The 1,589 MiB gap between backing and live pool allocations is an upper
bound on potentially unused backing at activation. Some blocks may be
needed later. The grant also covers CUDA context and driver headroom.
A smaller fixed grant needs full execution high-water measurements and
a maximum-shape regression. See the [audit](../../../docs/native-execution-boundaries.md).
