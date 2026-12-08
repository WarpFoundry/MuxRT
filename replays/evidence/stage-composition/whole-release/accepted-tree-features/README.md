# Retain only committed DSpark tree features

The 8B FP8 target ran on the same RTX 5060 Ti using the same service executable and FP8 operators. Two otherwise identical DSpark adapters selected the next request-local hidden features. The original always concatenated every verifier tap and gathered the accepted nodes with a device index tensor. The candidate concatenated just the committed prefix when the accepted path followed consecutively numbered nodes. Side paths retained the indexed gather. A unit test overwrote the borrowed graph taps between scheduler turns and checked both resulting feature tensors.

Each arm started one service per panel, with four warmups, cooperative yield hints, worker CPUs 0–7, 12 verifier rounds per turn and batch one. The candidate ran before the control. Every timed input/output sequence and all three counters matched on a per-request basis. The short release retained its 11-position proposal horizon. Each cancellation arm contributed 16 timed replacements over two other starts.

| Panel | Exact requests per arm | Verification rounds | Proposed / accepted | Decode tok/s, control → candidate | Request tok/s, control → candidate | Replacement P95, control → candidate |
|---|---:|---:|---:|---:|---:|---:|
| long | 64 | 2,660 | 37,240 / 6,304 | 106.955 → 106.992 | 95.034 → 95.069 | 209.05 → 207.76 ms |
| short | 42 | 393 | 8,646 / 2,289 | 211.305 → 211.374 | 183.408 → 183.454 | 149.80 → 149.56 ms |

These paired timings measure one service start per throughput arm. The comparison distinguishes storage and indexing work from changes to proposal acceptance. [Long comparison and cancellation tails](long/summary.json) · [Short comparison and cancellation tails](short/summary.json)
