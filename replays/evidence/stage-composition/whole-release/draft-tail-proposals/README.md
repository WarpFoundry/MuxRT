# Draft graph reuse on short remaining prefixes

The immutable MTP package in the [selected six-panel suite](../mtp-turn-ownership/selected/suite/README.md) uses eager draft proposals when fewer than three fit. The [candidate](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/whole-release/draft-tail-proposals/candidate.patch) replays the resident width-three draft graph when there is enough graph capacity and keeps only the required proposal prefix. Target verification, explicit stop handling, release limits and weights are identical. Each panel used four fresh service starts in candidate, control, control, candidate order. Each start warmed four requests and replayed the full panel at batch one on worker CPUs 0–7. All 704 requests matched the reference outputs. The archived receipts bind the uninstrumented traces to the controller, grant and request policy.

| Workload | Control decode / request tok/s | Candidate decode / request tok/s |
|---|---:|---:|
| Short, 48 requests per start | 352.477 / 318.475 | 352.483 / 318.314 |
| Long, 128 requests per start | 342.403 / 328.459 | 342.139 / 328.167 |

The same long prompt (MBPP/527) incurred one extra verification round in both candidate repetitions. All other per-request proposal, acceptance and round counts matched the control, including every short request. The selected release keeps its original tail behavior.

A separate synchronized diagnostic replay used four warmups and the first occurrence of each of the 16 distinct short prompts. All 16 outputs in each arm matched. Of 372 rounds, only eight proposed one token and five proposed two. For one proposal the median draft phase increased from 1.552 to 1.875 ms. For two proposals it decreased from 2.238 to 1.878 ms. Both diagnostic arms used the same synchronization boundaries. Use the uninstrumented crossover for throughput.

Apply the [control observation patch](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/whole-release/draft-tail-proposals/observe-control.patch) to the original adapter, or the [candidate observation patch](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/whole-release/draft-tail-proposals/observe-candidate.patch) after the candidate patch. The compressed observations list the remaining budget, useful proposal width, draft and target capture flags, accepted proposals, draft microseconds and remaining round microseconds in order. [Paired rates and round statistics](summary.json)
