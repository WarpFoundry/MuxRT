# Activation fingerprints and resumed batch transport

## Startup

An installed stage can share several package initializers with its device provider and the worker runtime. The identity probe now reads each shared origin once during that probe. Every selected module still records its full parent chain, source digest, executable bytecode digest and declared profiling dependencies. A later probe reads the files again. The regression changes an initializer between probes and verifies that both stages observe its new identity without importing model code. [Identity probe](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/platform/python/runtime/python_identity.py) · [Regression tests](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/runtime/test_profile_namespace.py)

The comparison ran both probe implementations against the same interpreter, distributions and installed plugin sources. Each pair returned the same serialized identity digest. Read counting ran separately from the 24 timed observations per arm on CPU 18. The times include distribution enumeration and Python source discovery in a running interpreter. They exclude process startup, weight loading and device warmup. [Samples and digests](identity.json)

| Deployment | Source reads before / after | Median probe time before / after (ms) |
| --- | ---: | ---: |
| Managed worker | 32 / 18 | 14.45 / 14.17 |
| DSpark and CUDA | 40 / 22 | 15.07 / 14.62 |
| DFlash with cooperative turns and output framing | 40 / 22 | 14.95 / 14.58 |

To reproduce, extract the control probe with `git show cf528bd:src/runtime/python_identity.py > /tmp/muxrt-control-probe.py`. From the repository root run `taskset -c 18 python3 -m replays.benchmarks.stage_composition.profile_source_reads /tmp/muxrt-control-probe.py src/runtime/python_identity.py /tmp/probes.json`.

## Worker transport

The dispatcher chooses the eligible sessions and reserves resources. The instance transport serializes the session IDs directly from those admitted rows into the existing continuation command. With journaling disabled it skips the temporary JSON tree and owned copies of the IDs. When journaling is enabled, the same frame supplies the recorded membership. Start and resume commands share batch receipt handling. Result order, per-row errors and grant acknowledgments still use the existing protocol. [Transport](../../../../../src/platform/crates/host/src/worker/command.rs) · [Scheduled batch execution](../../../../../src/platform/crates/host/src/worker/scheduled.rs)

A CPU fixture runs an isolated resident worker over its normal pipes. It checks the requested row IDs and order, then sends the same progress record for every member. The controller validates every receipt. Each width had four fresh starts per implementation with 100 warmup calls and 1,000 measured round trips per start. Both process trees used CPU 18. The two four-start crossovers reversed the order. [Benchmark](../../../../benchmarks/scheduler_ticks/resumed_batch_pipe.rs) · [Raw timings](worker-pipe.json.gz) · [Summary](batch-summary.json)

| Width | Median before / after (µs) | P95 before / after (µs) |
| ---: | ---: | ---: |
| 2 | 4.15 / 3.93 | 4.30 / 4.09 |
| 4 | 5.07 / 4.77 | 5.26 / 4.97 |
| 16 | 11.05 / 9.39 | 11.61 / 9.76 |
| 64 | 29.37 / 26.88 | 30.11 / 27.56 |

Run `cargo bench --locked -p muxrt --bench resumed_batch_pipe`. To compare older controllers, use the same benchmark source and registration in each checkout.

On CUDA, eight concurrent diffusion clients submitted distinct noise inputs to a package limited to four sessions. Four starts per arm contributed 640 measured request latencies each. Every output matched the isolated latent for that input. Both arms returned identical stage bindings and fixed grants. Pooled client median fell from 2.23 to 2.11 ms and P95 from 5.47 to 4.51 ms. Per-start medians varied in both groups. The GPU measurement includes queuing and device work. [CUDA runs](cuda-batches.json.gz) · [Replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/diffusion_batches.py)

## Independent workloads

