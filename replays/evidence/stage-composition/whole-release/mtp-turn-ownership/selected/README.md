# MTP package selection

AxonMill commit `c8c3420` lets the release declare `verifier_output_scope` under its speculative decoder options. The default `round` scope makes live verifier outputs private after each verification. The `turn` scope borrows them during uninterrupted package execution and materializes resumable state before returning to MuxRT. Both scopes honor the request's stop IDs. Selection happens when building or loading the release.

The short release retains the per-round default. The preceding short comparison found a small gain on full-length requests, lower throughput on the EOS workload, and a higher next-response P95 after cancellation. The long release explicitly selects turn ownership based on the two-start-per-arm long crossover. The qualification changed no model weights, placement, graph capacity or scheduler budget.

The final default short release reproduced all 48 EOS-qualified outputs, including the three 35-token results. Two interleaved 256-token requests on the final long release reproduced their independent outputs and released the fixed grant. [Release hashes and rates](profiles.json) · [Short manifest](short-manifest.json) · [Long manifest](long-manifest.json) · [EOS receipt](explicit-eos-receipt.json) · [Long session switches](interleaved.json)
