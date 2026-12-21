# Phase handle lifetime and reuse

The CPU test times a phase with two nodes per group using pre-existing immutable handles.
Build the same source against the headers from 092721b1 and this revision.
With nlohmann/json on the include path, run from the MuxRT root.

```sh
work=$(mktemp -d)
git archive 092721b1 src/platform/native/include | tar -x -C "$work"
src=replays/benchmarks/native_stock/phase_handles.cpp
g++ -O3 -std=c++17 -I"$work/src/platform/native/include" "$src" -o "$work/before"
g++ -O3 -std=c++17 -Isrc/platform/native/include "$src" -o "$work/after"
for i in $(seq 1 6); do
  for side in before after after before; do taskset -c 2 "$work/$side"; done
done
```

Core Ultra 7 265K, GCC 12.3, 256 warmup steps then 20,000 timed steps.
Median ns per step across 12 pairs in host.json fell from 657.5 to 653.5 for one group,
1978.5 to 1422 for 64 and 5833 to 3903.5 for 256.

For the CUDA screen use the same BF16 Qwen3-0.6B graph as in ../device-bound,
with capacity 640 and the control worker built against 092721b1.
Run replays.benchmarks.graph_baseline with --screen-worker CONTROL --turns 16
for each import. Decompress both JSON files and run the following from AxonMill.

```sh
python3 -m axonmill.compilers.compare_stream_workers /path/to/onnx.json /path/to/pt2.json
```

compare.json records both launch orders. All measured token sequences matched and
peak deltas were zero. Minimum first-token speedups were 0.985x and 0.993x,
and minimum decode ratios were 0.9982x and 0.9997x respectively.
This worker comparison shows no consistent GPU speedup. External qualification remains open.
