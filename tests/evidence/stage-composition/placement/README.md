# Package placement before worker loading

A Whisper package advertised two encoder profiles. One required version 1 but offered version 2 on the same CUDA device. The other retained its original encoder and greedy decoder. Both the local deployment and a deployment falling back from a loopback registry selected the healthy profile. The CUDA worker confirmed both stages and returned the 23 archived tokens. Only index requests reached the remote registry. Run `python3 -m tests.benchmarks.stage_composition.whisper_placement PACKAGE WAV WORKER_PYTHON SERVICE OUTPUT` with the waveform-graph Whisper package and qualification clip. [Service receipts](whisper.json)

A separate resolver timing test used a loopback version 1 index with a native profile and zero, one or eight incompatible Python profiles. All targeted the same CUDA inventory fixture. The Python profiles requested INT8 and offered FP16. The previous and current controllers selected the same native plan in each condition. Each command performed the online index lookup. No worker or model was loaded. A wrapper counted calls to the real Python interpreter. Following one warmup per executable, four matched invocations per executable ran in counterbalanced order.

| Incompatible profiles | Previous adapter starts per call | Current adapter starts per call | Previous median | Current median |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 6.87 ms | 6.56 ms |
| 1 | 1 | 0 | 30.31 ms | 6.78 ms |
| 8 | 8 | 0 | 191.76 ms | 8.29 ms |

The times cover the resolver process, local HTTP request, candidate selection and serialization. The native-only regression in `tests.integration.release_index` also checks that the rejected Python target never calls the optional adapter. [Per-invocation times and executable hashes](registry-clock.json)
