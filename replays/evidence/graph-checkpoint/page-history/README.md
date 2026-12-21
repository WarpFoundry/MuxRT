# Private page history metadata

Baseline bd5d4f02 and the new header were built with GCC 12.3 on the same
machine. The [host probe](../../../benchmarks/page_history.cpp) counts
requests to scalar operator new across the entire history, including its
initial directory lease. The backing arena is prepared before measurement.
These numbers do not measure process RSS, GPU memory or live allocations.
Each history validates every written index and releases its leases.

| Capacity | Rows appended | Calls before / after | Requested bytes before / after | Median ns before / after |
| ---: | ---: | ---: | ---: | ---: |
| 640 | 1 | 8 / 5 | 2812 / 384 | 119 / 72 |
| 640 | 512 | 1070 / 556 | 49764 / 41520 | 14855 / 10881 |
| 131072 | 1 | 8 / 5 | 491932 / 384 | 2232 / 71 |
| 131072 | 512 | 1070 / 556 | 538892 / 41632 | 16855 / 10966 |

Compile separately against each revision's native headers. Run the two
executables in ABBA order six times. Each JSON line gives total calls and
bytes for its iteration count and average nanoseconds per history.
See [before](before.jsonl) and [after](after.jsonl).

```sh
g++ -std=c++17 -O3 -I"$REV/src/platform/native/include" \
  replays/benchmarks/page_history.cpp -Wl,--wrap=_Znwm -ldl -o "$EXE"
```

## CUDA replay

Both workers were built locally with extensions/graph-cuda/build.sh and
MUXRT_GRAPH_ARCH=sm_120. The host was the memory archive. The [fixed
plan](../decoder-promotion/fixed-plan.json), ONNX weights and manifest
were unchanged. The baseline worker was rebuilt from source, so its
binary digest differs from the earlier release archive. Only the worker
changed between the two measured directories. The same session budget
applies to both.

Each token offset has two reports with reversed worker order. Each tests
three lengths with 24 alternating pairs, a full-logit diagnostic and
top-eight checks on 17 output positions. AxonMill 2e389e3 verified both
[the initial range](pair.json) and [the second range](pair257.json).
Outputs matched. Neither phase showed repeatable end-to-end improvement.
These are worker comparisons, separate from the vLLM release gate.

Run from MuxRT with OLD and NEW pointing at independent deployment
directories using the fixed plan and their respective workers.

```sh
for start in 0 257
do
  suffix=$start
  if [ "$start" = 0 ]; then suffix=; fi
  python3 -B -S -m replays.benchmarks.graph_layouts "$HOST" "$OLD" "$NEW" \
    --compare-workers 16 128 512 --token-start "$start" > "$OUT/forward$suffix.json"
  python3 -B -S -m replays.benchmarks.graph_layouts "$HOST" "$NEW" "$OLD" \
    --compare-workers 16 128 512 --token-start "$start" > "$OUT/reverse$suffix.json"
  (cd "$AXONMILL" && python3 -B -S -m axonmill.compilers.compare_workers \
    "$OUT/forward$suffix.json" "$OUT/reverse$suffix.json") > "$OUT/pair$suffix.json"
done
```
