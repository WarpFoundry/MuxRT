# Projected XPress with isolated draft history

The candidate combined the package-owned projection and refinement graph with the private DFlash input window from d3ef940. The control used the previous full-attention draft cache adapter and a separate vocabulary projection. The same controller ran both. The target and draft weights, verification width, package manifests, GPU operators, warmups and 12,928 MiB device reservation matched. The AxonMill source files were `evidence/dflash/target.py` and `axonmill/runtime/xpress_refiner.py` at f6c5c29. Each panel used a fresh service, four warmups, worker CPUs 0–7, batch one and cooperative yields. Each arm ran once per panel. All input and output token IDs, proposals, acceptances and verification steps matched per request.

| Panel | Exact per arm | Decode tok/s (control / candidate) | Request tok/s (control / candidate) | Replacement P95 ms (control / candidate) |
|---|---:|---:|---:|---:|
| long | 64 | 117.946 / 117.948 | 113.347 / 113.346 | 102.85 / 102.82 |
| short | 42 | 242.642 / 242.516 | 213.236 / 213.076 | 92.34 / 92.69 |

Each cancellation arm timed sixteen replacements at offsets of 45, 60, 90 and 120 ms. A separate two-session test interleaved two distinct 256-token requests under a 25 ms scheduler budget. It verified both frozen sequences, rejection of an oversized request and release of the 13,184 MiB device grant at shutdown. [Package implementation fingerprints](profiles.json) · [Two-session receipts](sessions.json) · [Long timings](long-summary.json) · [Short timings](short-summary.json)

Use the [public panel and cancellation replay instructions](../../draft-cache/README.md) with the implementations recorded in the fingerprints. The graph change is entirely within the model package. The manifest hash alone cannot distinguish these providers.
