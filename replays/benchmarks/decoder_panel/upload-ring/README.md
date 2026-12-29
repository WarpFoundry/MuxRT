# Bounded upload replay

Build either trial from a checkout containing commit ca153457. Use the native
mixed worker build prerequisites, including CUDA_HOME, nlohmann/json.hpp on
the C++ include path, jq, patch and GNU binutils. From the repository root run

```bash
trial=replays/benchmarks/decoder_panel/upload-ring
scratch=$(mktemp -d)
for arm in always batchOnly; do
    bash "$trial/build.sh" "$arm" "$scratch/$arm" "$checkpoint" "$layout"
done
```

Set checkpoint to the original FP4-Local directory and layout to its verified
tensor layout JSON. Omit both final arguments for a build without GPU checks.
The optional check overwrites the source after each of 23 copies, verifies
all destinations after ring destruction, forces the budget fallback and
checks real routed experts. The worker uses the archived broad plan.

The worker thread owns three pinned slots and completion events. Transfers and
consumers stay on the same per-thread stream. The CPU can prepare later uploads
without waiting on the entire stream. Reusing a slot waits for its own event.
The always trial stages host-backed misses and restores. The batchOnly trial
limits staging to multi-row requests. Neither variant changes the model package.
See [service results](../../../evidence/graph-checkpoint/qwen4-fp4-local/upload-ring/).
