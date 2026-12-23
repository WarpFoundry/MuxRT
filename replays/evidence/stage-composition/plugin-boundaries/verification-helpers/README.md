# Worker-local verification and fixed-grant profile identity

A release may call the legacy ABI 1 verification helpers inside its decoder. The package owns its verification graph, stopping policy, device cache and committed path. The installed helper walks the host-visible predictions. The placement and dispatch layers continue to see work at the same package-defined boundaries.

## A stale CUDA measurement with the same plan

One projection release declared the public helper module in its memory profile. A fixture changed the storage used at stage binding from one byte to 64 MiB by updating only the installed implementation behind that public import. Each configuration ran twice with the same release, resolved plan and input. Every projection returned 6. The table gives the tensor bytes in the service's profiling receipt.

| Launch | Earlier probe | Updated probe |
| --- | ---: | ---: |
| Initial implementation | 1, measured | 1, measured |
| Same implementation | 1, cached | 1, cached |
| Changed implementation | 1, cached | 67,108,864, measured |
| Same changed implementation | 1, cached | 67,108,864, cached |

The earlier probe identified the public import file. The updated probe follows the implementation modules exported by the ABI and includes them in the cached measurement's identity. A release can list its own additional dependencies in `memory_profile.python_modules`. The fixture remained within its startup budget throughout. It demonstrates reuse of a stale measurement, without inducing an out-of-memory failure. [Device receipts](profile.json) · [Fingerprinting](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/platform/python/runtime/python_identity.py) · [Fixture](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/runtime/installed_stage_profile.py)

## Decoder costs

The tree helper selects the first matching child in proposal order and advances along that path. A regression covers siblings proposing the same token. The linear experiment iterates proposals and predictions together and preserves the accepted count at an EOS, mismatch or token cap. Both algorithms run inside the worker. [Implementation](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/plugins/llm/decoding/verification.py) · [Tree and row tests](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/speculative_tree.py)

A CPU 14 benchmark repeated each input 20,000 times per sample in control/candidate/candidate/control order over three cycles. An 11-position main tree path took 2.944 / 0.947 µs (earlier / updated). An alternate path took 1.042 / 0.336 µs. For 15 accepted linear proposals, medians were 0.846 / 0.730 µs. These values isolate traversal of host-visible token IDs. They exclude model execution, GPU readback and service transport. [All inputs, returned paths and timings](host.json)

## Reproduction

From the repository root, run the CPU comparison with the previous and measured implementations. The physical profiling replay needs a CUDA worker interpreter with its device dependencies and the fixture's temporary Python module directory on its import path.

```bash
export PYTHONPATH="$PWD/src:$PWD"
git show 8ff449e:src/plugins/decoding/verification.py > "$OUT/control.py"
git show baae84a:src/plugins/decoding/verification.py > "$OUT/experiment.py"
taskset -c 14 python3 -m replays.benchmarks.decoder_contention.host_verification \
  "$OUT/control.py" "$OUT/experiment.py" "$OUT/host.json"
python3 -m replays.runtime.installed_stage_profile "$WORKER" target/release/muxrt \
  "$OUT/profile.json" --change-verifier
```

The throughput measurements use the [public service panel](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/panel.py) with the frozen packages, original output budgets and explicit stop IDs. Each measured service pins the worker to CPUs 0–7. The startup receipts record the controller digest, release, device, fixed grants, stage bindings and output digest. [Panel comparison](final-panel.json) · [Other starts](repeat-rates.json)

## Frozen service workloads

The tree-only screen reached two of twelve archived generation rates. On 8B long inputs it delivered 112.502 decode and 105.627 end-to-end tok/s. The subsequent run with both host changes delivered 112.282 and 105.415. All six final workloads reproduced their 388 reference sequences. None of the twelve final rates reached the previous archive high. On 4B short inputs the two final decode measurements (250.026 and 250.005 tok/s) fell between the paired control starts (250.178 and 249.971). No deployment default changed. [Tree screen](tree-panel.json) · [Final panel](final-panel.json) · [Control and candidate starts](repeat-rates.json)

Two four-model service starts completed twelve scheduled requests per role in total. Pooled P95 from scheduled arrival to completion was 36.47 ms for speech, 371.12 ms for generation, 13.96 ms for embedding and 14.11 ms for decision. All speech arrivals met their 120 ms deadline. In a separate 73-utterance corpus the faster speech configuration had medians of 19.916 and 20.745 ms, versus an archived best of 19.826 ms. An Intel NPU task and a competing CPU workload also completed on their assigned devices. [Mixed requests](mixed-comparison.json) · [Speech corpus](speech-history.json) · [Device routing](npu.json)

## Ownership of model state

The CUDA provider owns the physical KV pages, per-stream completion events and format-specific buffers. The shared prefix index references those pages and the dispatcher accounts for the grant. Native and INT8 page tests exercised forked tails, two asynchronous readers, page reuse and final release. Both formats returned to zero pool bytes. The proposal index now lives with the decoding implementations that use it. Published ABI imports resolve to the same class objects as the provider imports. Old catalogs naming those modules include the underlying implementation in the cached profile identity. [CUDA implementation](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/plugins/devices/cuda/kv_pages.py) · [Concurrent reader receipts](cuda-pages.json) · [Decoding index](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/plugins/llm/decoding/continuations.py)

## Locating verification cost

Six short requests from each of the two frozen releases supplied actual host verifier inputs. Replaying the 47 linear calls in the 4B capture took 0.552 µs per call before the change and 0.493 µs after. The 51 tree calls in the 8B capture took 2.125 and 0.714 µs respectively. Every call returned the same tokens and committed path. These CPU measurements and the instrumented GPU runs are separate from the service throughput panel. [4B replay](real-4b.json) · [8B replay](real-8b.json)

To repeat a diagnostic, set `TMPDIR` to a local filesystem with room for the materialized release. Use the deployment's original frozen reference, output cap and stop IDs.

```bash
python3 -m replays.benchmarks.decoder_contention.verification_inputs \
  "$DEPLOYMENT" "$REFERENCE" target/release/muxrt "$OUT/packets.json.gz" \
  --requests 6 --tokens 64 --stop-id 151643 --stop-id 151645 --graph-timing
taskset -c 14 python3 -m replays.benchmarks.decoder_contention.host_verification \
  "$OUT/control.py" "$OUT/experiment.py" "$OUT/replay.json" \
  --loops 1500 --recorded-inputs "$OUT/packets.json.gz"
```

On the same six requests the 4B target verification graph took 22.681 ms per replay at the median, and the proposal graph took 2.192 ms. The corresponding 8B medians were 24.718 and 1.799 ms. CUDA events bracketed graph replay on the calling stream. The totals only include completed intervals observed at host verification boundaries. They exclude eager operations and service transport. [Device timings](device-times.json) · [4B capture](4b-device.json.gz) · [8B capture](8b-device.json.gz)
