# Direction of projection tails

On 24 December 2026 we tested one fixed prefill schedule per process
on an RTX 5060 Ti 16 GiB. The probe splits each stage into the projections
feeding it and the projection returning to the residual stream. The two
stage names in [the grid](grid.jsonl) are mixer and feed-forward. All Delta
and attention blocks use the same pair. Each stage has four choices.

* scalar keeps both partial rows on the scalar path.
* input uses matrix tails only on incoming projections.
* output uses matrix tails only on returning projections.
* matrix uses matrix tails in both directions.

The [previous screen](../rounding-pairs/) supplies the same BF16 setup,
graph rounding, historical references and scalar control. No new reference
process was used. One forward pass covers only the union of their correct
answers. This development subset can reject policies but cannot establish
a full score, timing improvement or qualification.

| Size | Required | Schedules | No losses | Common losses |
|---|---:|---:|---:|---|
| 2B | 134 | 16 | 1 | None |
| 4B | 189 | 16 | 0 | 11095 |

On 2B only the existing all-matrix schedule retained all required answers.
On 4B none improved retention over the previous best. No new runtime
option is enabled. An initial probe put its overrides inside a disabled
build branch. We discarded those captures and ran the full grid again.
The replay now compares all eight unsplit controls byte for byte against
the earlier probe, including scores.

Apply `patch -p1 < probe.patch` at 5ea78f6a and build extensions/hybrid-cuda
with CUDA 13, cuBLAS and MUXRT_HYBRID_ARCH=sm_120. Check the [worker
digest](worker.sha256). Replace both hybrid workers in a disposable
a61f45d6 runtime. Run `bash grid.sh HOST MODELS QUESTIONS HYPERFLARE_BF16_DIR NEW_OUTPUT`.
Only the probe reads these environment variables. Run `bash recheck.sh`
here for offline verification.
