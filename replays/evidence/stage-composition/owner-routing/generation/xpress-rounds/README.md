# Time spent inside a short 4B verification round

A diagnostic XPress package placed CUDA events on the worker stream at six boundaries and recorded host timestamps at the same points. It deferred reading event times until request completion. Each of 42 measured requests matched the frozen input, output and prior proposal, acceptance and verification counts. Four warmups are retained in the raw file and excluded from the summary. The sample covers 369 complete speculative rounds. Three final anchor-only predictions used the separate tail path.

| Round segment | Mean stream time, ms | Share of stream interval |
|---|---:|---:|
| Assemble draft inputs | 0.047 | 0.2% |
| Run draft and advance its cache | 3.362 | 11.5% |
| Refine proposals | 2.218 | 7.6% |
| Assemble target block and verify it | 23.579 | 80.6% |
| Read accepted-path inputs on host | 0.028 | 0.1% |
| Commit accepted state and features | 0.034 | 0.1% |

Event intervals include gaps between submitted kernels. The host can wait for previously enqueued work when it reads back predictions. Adding host and stream measurements would double count overlapping time. These instrumented calls locate the most expensive stage and are excluded from throughput qualification. The target verifier accounts for the largest interval in this workload.

[Tested instrumentation](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/owner-routing/generation/xpress-rounds/instrumentation.patch) · [Per-round measurements](rounds.jsonl.gz) · [Summary](summary.json)
