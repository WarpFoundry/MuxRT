# Host page descriptors under sliding attention

The execution layer retains absolute page IDs for readers, rollback and the
device directory. When the retired prefix is at least as long as the live
suffix, it moves that suffix to the beginning of its host vector. Each move
can be charged to a retired descriptor. The vector keeps its high-water
allocation. A pinned snapshot can delay retirement. Full histories grow
as before, and the logical device directory still covers the whole capacity.

## Host test

GCC 12.3, one history, 16 rows per page, 129-row window, 131072 positions,
one row appended per turn. Compare 595e9b75 and this revision using the
same [probe](../../../benchmarks/page_history.cpp). The figures are the
largest individual scalar operator new request in each interval in bytes.
The two physical policies (on-demand pages and a preallocated ring) gave
the same maxima. See [before](before.jsonl) and [after](after.jsonl).

| Positions, end exclusive | Before | After |
| --- | ---: | ---: |
| 0–1024 | 5264 | 1064 |
| 1024–16384 | 59696 | 64 |
| 16384–131072 | 458752 | 64 |

The backing arena was created before measurement. Its live charge at the
three boundaries stayed at 67840 bytes for on-demand pages and 68096 for
the ring in both versions. These counters do not measure total process
memory or per-token GPU allocations.

From the MuxRT root set REV to the checkout whose headers are under test.
Use the current probe for both runs.

```sh
g++ -std=c++17 -O3 -I"$REV/src/platform/native/include" \
  replays/benchmarks/page_history.cpp -Wl,--wrap=_Znwm -ldl -o "$EXE"
"$EXE" --window
```

The paged_rows.cpp fixture also releases a pinned snapshot during an
uncommitted append, abandons the append and retries after injected mapping
failures. It checks device directory contents and allocation bounds over
4096 pages. It passed with AddressSanitizer and UndefinedBehaviorSanitizer.

## CUDA verification

On RTX 5060 Ti with the new sm_120 worker, both frontends matched the
diagnostic reference for [sliding attention](window.json.gz),
[shared scores](scores.json.gz) and [batched ring wrap](ring.json.gz).
The first two used AxonMill b02e367 for planning. The last used the updated
prefix tool in f2e7a5e. The new verifier also accepted the four shared-score
packages and both 57-group full-history deployments.

```sh
for test in graph_window graph_score_window graph_ring
do
  python3 -m "replays.benchmarks.$test" "$HOST" "$WORKER" "$AXONMILL/axonmill/compilers/prefix.py"
done
```

The [full-history control](paired.json.gz) used the
[deployed BF16 setup](../deployed-stream/) in ONNX old/new and Torch new/old
order. All 96 timed responses matched the stored native trajectories.
New/old median decode throughput ratios were 0.997, 1.000 and 1.000 at
16, 128 and 512 input tokens. This single run establishes no speedup and
does not repeat external qualification.
