# Package placement before worker loading

A Whisper package advertised two encoder profiles. One required version 1 but offered version 2 on the same CUDA device. The other retained its original encoder and greedy decoder. Both the local deployment and a deployment falling back from a loopback registry selected the healthy profile. The CUDA worker confirmed both stages and returned the 23 archived tokens. Only index requests reached the remote registry. Run `python3 -m replays.benchmarks.stage_composition.whisper_placement PACKAGE WAV WORKER_PYTHON SERVICE OUTPUT` with the waveform-graph Whisper package and qualification clip. [Service receipts](whisper.json)

A separate resolver timing test used a loopback version 1 index with a native profile and zero, one or eight incompatible Python profiles. All targeted the same CUDA inventory fixture. The Python profiles requested INT8 and offered FP16. The previous and current controllers selected the same native plan in each condition. Each command performed the online index lookup. No worker or model was loaded. A wrapper counted calls to the real Python interpreter. Following one warmup per executable, four matched invocations per executable ran in counterbalanced order.

| Incompatible profiles | Previous adapter starts per call | Current adapter starts per call | Previous median | Current median |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 6.87 ms | 6.56 ms |
| 1 | 1 | 0 | 30.31 ms | 6.78 ms |
| 8 | 8 | 0 | 191.76 ms | 8.29 ms |

The times cover the resolver process, local HTTP request, candidate selection and serialization. The native-only regression in `replays.integration.release_index` also checks that the rejected Python target never calls the optional adapter. [Per-invocation times and executable hashes](registry-clock.json)

### Discovery while another process holds VRAM

An external Torch process allocated a 640 MiB CUDA tensor before service startup. The deployment selected the Qwen3-8B FP8 DSpark package with a 15,360 MiB fixed GPU grant. Each service received one request during pressure and a second request after the external process exited. The binary, GPU, model package, input and grant were identical across both starts.

Previously the catalog kept its initial 14,809 MiB reading as the domain capacity. A later live reading of 15,609 MiB could not admit the model. With corrected discovery the CUDA domain reported 15,850 MiB of usable physical capacity. The first request expired in the queue after 1,200 ms without dispatch. When free memory recovered to 15,609 MiB, the same service admitted the model with its full grant and reproduced the eight reference tokens. The device reserve was 128 MiB. This exercises cold admission after an external release on one GPU. [Both service receipts](transient-vram.json)

The Rust release-index resolver and Python local catalog both discover physical capacity. With a separate 512 MiB tensor and its CUDA context alive, the Rust resolver recorded 15,850 MiB on the corrected binary and 14,937 MiB on the earlier one. The shared host domain on the corrected binary matched Linux `MemTotal` (31,446 MiB). A second replay ran an independent CPU job while a CUDA request waited, released external memory and resumed a denoiser at its confirmed step. Reproduce the latter with `python3 -m replays.scheduler.device_headroom WORKER_PYTHON OUTPUT` after building the service and `stream_input` example in release mode.
