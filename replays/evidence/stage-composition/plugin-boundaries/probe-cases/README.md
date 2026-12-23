# Package-defined startup cases and instance activation

An optimized package can keep its fused runner intact or open individual stages. The deployment resolver checks the declared probe IDs, the instance activator sends the selected plugins their base and additional inputs under the instance grant, and the package executes them in its worker. The scheduler can route work once activation succeeds. The change adds one startup command per extra case and zero commands to a running inference step. The ordered results belong to that instance. [Layer ownership](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/repository-layout.md#execution-layers) · [Package contract](../../../../../docs/model-packages.md) · [Host activation](../../../../../src/platform/crates/host/src/worker/activation.rs)

## Six language panels on one GPU

The controls use the original release revisions. The treatment changes only the package manifest. The declared model, kernel and weight files are identical, as are each panel's stage bindings, fixed grants, worker CPU set, request policy and token sequences. The extra inputs use a single repeated synthetic token and lengths 16, 32, 64, 128 and 256, plus 512 for the long profiles. Each additional probe uses the original base probe configuration with its input IDs replaced. GPU runs take the same exclusive benchmark lock. Throughput pairs below are decoded tokens per decode second and generated tokens per complete request second. [Manifest differences](manifest-changes.json) · [Panel harness](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/panel.py)

| Panel | Requests | Original release | Initial case-enabled run | Final case-enabled run | Prior best per metric |
| --- | ---: | ---: | ---: | ---: | ---: |
| 08b-long | 128 | 367.02 / 351.79 | 366.73 / 351.53 | 366.82 / 351.51 | 367.15 / 352.00 |
| 08b-short | 48 | 370.61 / 332.18 | 372.54 / 336.32 | 372.70 / 336.36 | 373.29 / 337.13 |
| 4b-long | 64 | 124.68 / 119.41 | 124.63 / 119.54 | 124.72 / 119.61 | 124.72 / 119.61 |
| 4b-short | 42 | 249.98 / 219.19 | 250.16 / 219.37 | 250.08 / 219.26 | 250.16 / 219.46 |
| 8b-long | 64 | 112.03 / 105.18 | 112.24 / 105.38 | 112.20 / 105.33 | 112.27 / 105.42 |
| 8b-short | 42 | 214.96 / 186.33 | 217.72 / 188.43 | 217.69 / 188.41 | 217.34 / 188.11 |

Each column reproduced 388 frozen inputs and outputs. Against the archive through `26d49ee`, the original releases reached 0/12 records, the initial case-enabled releases 2/12 and the final case-enabled releases 4/12. Records are observed maxima on this device. Each trace includes the controller digest and a separate receipt. [Control report](control-language-report.json) · [Initial report](language-report.json) · [Final report](final-language-report.json) · [Final traces](final-language)

## Cold shape on the 8B short release

For the first occurrence of the 30-token MBPP input, decode took 455.1 ms on the original release and 308.6 and 309.0 ms on two separate starts of the installed case-enabled release. Those starts took 10.9, 15.0 and 14.1 seconds from manual start to ready, respectively. The startup times include model loading and vary across starts. In a separate diagnostic worker, the first invocation spent an extra 21.8 ms in 460 calls to the PyTorch linear operator compared with the repeated input. This measures only part of the cold delay. [Per-prompt timings](paired-times.json) · [Diagnostic profile](worker-profile.json) · [Alternating control and callback screen](crossover.json) · [Installed package repeat](installed)

Ten additional requests used five seeded prompts at lengths 21, 49, 77, 145 and 219, each run twice. Both releases produced identical sequences and step counts. At length 21 the first decode took 657.1 ms on the control and 623.1 ms with the declared probes. The corresponding repeats took 609.4 and 610.2 ms. The other four first runs differed by at most 1.1 ms. Warmup selection remains package- and profile-specific. [Held-out timings and outputs](unseen.json.gz)

## Four simultaneous models

Generation, streaming speech recognition, embedding and decision inference shared one GPU with the same fixed device grants (5258, 936, 1824 and 1624 MiB). Each role served six coincident arrivals per start. The speech target was 120 ms and the scheduler turn budget was 42 ms. The ABBA comparison adds synthetic cases only to the generation release. The final executable reran the original mixed deployment. All runs reproduced the reference results and held their grants. Each role's nearest-rank P95 is its slowest arrival. Historical bests come from 150 prior matching starts. [Timings and queue ownership](mixed-history.json) · [Raw replays](mixed.json.gz)

| Start | Generation active tok/s | ASR P95 ms | Generation P95 ms | Embedding P95 ms | Decision P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior best per metric | 366.54 | 29.23 | 364.82 | 6.26 | 4.58 |
| suffix-a | 361.60 | 34.87 | 371.03 | 7.75 | 8.41 |
| extra-suffix-a | 361.46 | 41.18 | 373.12 | 15.14 | 15.28 |
| extra-suffix-b | 361.50 | 39.50 | 374.87 | 13.22 | 10.17 |
| suffix-b | 363.47 | 35.94 | 370.73 | 10.26 | 10.51 |
| suffix-final | 360.61 | 37.69 | 371.30 | 12.29 | 12.05 |

On extra-suffix-a the slowest decision waited 10.13 ms to receive a turn, of which 7.06 ms overlapped the audio encoder and 2.86 ms overlapped embedding. On extra-suffix-b it waited 7.90 ms, of which 7.86 ms overlapped generation prefill. These waits occur at runtime after all startup checks. On the final build, the slowest decision took 12.05 ms, including 9.84 ms waiting for its first dispatch. Generation prefill and embedding overlapped that wait for 6.95 and 2.85 ms, respectively. All five mixed-workload records remain open.

## NPU and software verification

An Intel NPU diffusion package exercised three resident graphs under a 145 MiB host grant and reported 367,476 physically backed bytes. Both additional latent inputs completed. The SDK and service returned identical guided outputs. A second instance deliberately supplied one fp32 value to a stage expecting two. Startup failed at case 2. The original instance still served the expected latent and held the only remaining grant. [Activation receipt](npu.json) · [Failed peer and remaining grant](npu-isolation.json)

The final controller SHA-256 is `ff355c61697cd6c0fac783983e592cc6d0e4cc0f4521193c3f95f0283f29ad52`. The Rust workspace passed 183 tests and the scheduler-free SDK build passed 20. Local package selection and the cloud release index also passed. To repeat a language panel, select its original release revision and request policy from the receipts, apply the recorded case inputs to a second manifest, and run the panel harness on each deployment using the same frozen trace and CPU list. Compare against a separate checkout of the preceding evidence archive with the [historical comparison tool](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/whole_release_report.py).
