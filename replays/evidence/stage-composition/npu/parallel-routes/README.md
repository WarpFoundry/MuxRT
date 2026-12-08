# Deadline routing with different CUDA and Intel NPU stages

The original DDIM package and pre-composition controller served as the historical control. The staged package used a CUDA noise prediction provider and a full compiled step on Intel AI Boost. The warm workers ran real three-step inference. The historical arrival fixture adds 100 ms inside the CUDA worker and 130 ms inside the NPU worker to distinguish overlapping routes. Dispatch overlap includes those delays. The measured NPU activity counter separately confirms device execution.

Two independent starts per configuration used the order historical elastic, staged elastic, staged fixed, historical fixed, then the reverse. In every start the older flexible request ran on the NPU and the deadline request ran on the GPU. GPU error stayed below 1e-6 and NPU error below 0.002 against the scalar reference. Fixed runs confirmed both worker receipts against the retained grants. The CUDA plan held 417 MiB of GPU quota plus 768 MiB of host quota. The NPU plan held 145 MiB of shared host quota.

The urgent request took 104.60–105.19 ms on the staged elastic plans and 105.98–106.56 ms on the staged fixed plans. The corresponding matched whole-package controls ranged from 105.06–106.16 and 103.89–106.67 ms. All met the original 1,000 ms deadline. The small timing differences do not establish an inference speedup.

Generate the staged package using the fixture described in the [NPU stage qualification](../README.md). Run `python3 -m replays.scheduler.parallel_deadline_routes PACKAGE WORKER_PYTHON RESULT --engine SERVICE` for elastic grants and append `--fixed` for fixed grants. [Per-start times](summary.json) · [Raw grants, provider confirmations and device activity](trials.json.gz)
