# Direct writes into captured convolution history

This crossover changes one operation inside the immutable hybrid verifier package. The control concatenates the convolution state and new inputs and then copies the history to a stable buffer. During graph capture, the candidate writes the concatenation directly into that preallocated destination. Eager verification still allocates its ordinary result. The verifier already reuses its large recurrent snapshot storage. Its transaction commit and external graph outputs retain their previous ownership.

Each panel ran two fresh starts per arm in candidate, control, control, candidate order. The [selected MTP profiles](../mtp-turn-ownership/selected/README.md) provided the manifests, weights, controller binary, grants and stop policies. Batch size was one, worker CPUs were 0–7 and each service performed four warmups. Across all 704 service requests the archived token outputs matched the frozen references. Proposal, acceptance and verification counts matched between arms for each request.

| Workload | Control decode / request tok/s | Direct history decode / request tok/s |
|---|---:|---:|
| Short, 48 requests per start | 352.618 / 318.714 | 352.832 / 318.507 |
| Long, 128 requests per start | 342.418 / 328.563 | 342.755 / 328.875 |

Both long starts with direct writes exceeded both long controls on both measures. Short decode improved in the pooled sample, while end-to-end throughput decreased. No common default follows from these two comparisons. A separate long two-session service replay checked state ownership on interleaved requests and fixed-grant release. The selected six-panel suite predates this experiment.

[Package patch](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/whole-release/recurrent-history-storage/candidate.patch) · [Rates and verification counts](summary.json) · [Session switch and release checks](interleaved.json)
