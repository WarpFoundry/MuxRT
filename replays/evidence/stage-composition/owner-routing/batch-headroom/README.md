# Batch headroom and worker launch boundaries

The deployment planner resolves device constraints first. The worker launch resolver selects the package factory, standalone ABI script, native executable or device-supplied command. Stage binding and probe execution happen inside the worker at activation. The dispatcher sees a plan and its grants. Model stage calls stay in the worker. Six synthetic catalog cases produced byte-identical worker and plan JSON before and after extracting launch resolution. They cover managed Python, Python ABI, native ABI, a device-owned command, a device extending a managed runner, and a native executable with device arguments. The Rust workspace passed 189 tests and its minimal build passed 21. The Python timing, stage, adapter and interpreter suites passed 22. Catalog, external-device and fallback service/SDK checks also passed.

## Dispatch and device measurements

A first row has already been admitted when the dispatcher tries to form a batch. It now computes the logical ledger and physical headroom on demand when a wider batch claims additional memory. Requests with positive marginal demand still undergo both checks. The CPU benchmark kept 16 fixed-grant plans resident and provided a physical headroom sample. Both release binaries ran the same benchmark code pinned to CPU 12, with 1,000 warmups and 100,000 iterations per measurement, four starts per build. The median time for enqueue, dispatch and completion on a batch-capable plan fell from 2,606 to 1,971 ns with one row and from 4,055 to 3,292 ns with two. [Samples and binary identities](scheduler.json)

The CUDA DDIM example ran eight overlapping requests per burst with four allowed sessions. Each of four starts ran two warmup and 20 timed bursts, in control/candidate/candidate/control order. Each response matched the output obtained from its own noise input in isolation. The fixed grant held at 420 MiB on CUDA and 768 MiB on the host. Widths one through four ran in each start. Across 320 timed requests per build, client P50 moved from 2.086 to 1.965 ms and P95 from 4.577 to 3.767 ms. This measures the small denoising fixture on this host. [Replay code](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/diffusion_batches.py) · [Latencies by arm](diffusion-summary.json) · [Raw starts](diffusion.json.gz)

A separate Intel NPU replay exercised a positive incremental grant. Preparing width two acquired its grant once, then served 12 wide dispatches. Trimming returned 1 MiB, and a second grant supported 11 wide dispatches. A deliberately failing graph preparation preserved the 2 MiB base instance. All successful outputs matched the reference. [NPU grant receipts](npu.json)

## Concurrent models on CUDA

Speech, generation, embedding and decision requests arrived together, six per role per start. Both controllers served the same releases and input sequences, honored the fixed grants and cancellation, and matched their isolated outputs. The embedding comparison used an absolute tolerance of 1e-6. Each arm had 12 requests per role across two starts, so nearest-rank P95 is also the sample maximum.

| Controller | ASR P95 ms | Generation P95 ms | Embedding P95 ms | Decision P95 ms | Generation tok/s during requests |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 37.06 | 372.68 | 12.95 | 9.24 | 361.87 |
| Candidate | 37.01 | 369.99 | 10.81 | 11.06 | 362.72 |

Both arms met all 120 ms audio deadlines. The decision tail was slower in this run. The first candidate start met zero of the five individual records across 254 comparable historical starts. [Results](mixed-summary.json) · [History](mixed-history.json) · [Request traces](mixed.json.gz)

## Session timing and a package-stage experiment

On 48 frozen Qwen3.5-0.8B short requests, median service time was 183.710 ms. The median sum of timed worker steps was 182.416 ms and opening the session took 0.128 ms. The median service time remaining after subtracting both per request was 1.175 ms. These are separate medians. Instrumentation is opt-in and distinguishes session creation or append from model execution on a combined worker turn. [Timed requests](position-prefix/timed.jsonl.gz) · [Measurement receipt](position-prefix/timed-receipt.json)

An experimental CUDA prefill provider prepared position and rotary data at activation for default Qwen3.5 text RoPE. The baseline was the packed short MTP package with four-layer yield points and the same checkpoint. To reconstruct the experimental release, start with Qwen3.5-0.8B-MTP-Packed-Snapshot-short, use layer_prefill.py from Qwen3.5-0.8B-MTP-Interactive-Position-Table at the digest in the summary, add the archived provider as position_prefix.py and install the archived manifest as muxrt_model.json. The control and trial used the same controller, CPU affinity, fixed grants, target and draft. Each of four starts served the same 48 requests. Both candidate runs were slower in whole-request throughput (334.48 and 331.27 tok/s versus 336.33 and 336.37). The production provider remains the packed short release's original selection. All tokens matched. Six interleaved state cases also matched 50 tensors per case against eager execution. [Stage source](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/owner-routing/batch-headroom/position-prefix/position_prefix.py) · [Manifest](position-prefix/manifest.json) · [State parity](position-prefix/state-parity.json) · [Rates and implementation digest](position-prefix/summary.json)

## Stage selection across input types

The CUDA Omni Thinker package selected audio, vision, causal text and a bounded text-turn provider. Image, audio and joint inputs produced the archived text and token IDs. Concurrent image and audio sessions overlapped for 439 ms and reproduced their individual results. Plan ID, four provider bindings and fixed backing matched the preceding qualification. This exercises Thinker text output. [Omni service receipt](omni.json)

The 0.8B, 4B and 8B Qwen packages served 388 frozen short and long requests. All output token sequences matched. Each activation matched its expected revision, bindings, affinity and fixed grants. The candidate reached 0 of the 12 historical decode and whole-request rate maxima. [Per-panel comparisons](language-report.json) · [Frozen workload replays and receipts](language)
