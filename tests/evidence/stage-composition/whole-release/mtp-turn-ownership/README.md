# Ownership of graph outputs across MTP turns

The Qwen3.5-0.8B worker keeps verified token IDs and hidden states in graph-owned storage while one synchronous decode turn continues. Before returning a resumable request to the dispatcher, it copies the live prefix into session-owned tensors and points the next anchor at the private copy. A terminal request can release its scratch immediately. The one-round entry point retains its original private-output behavior. The implementation belongs to the model release (AxonMill commit `74f1bd6`). The MuxRT scheduler and device quotas are identical across arms.

Each panel ran four independently started workers in candidate/control/control/candidate order on the RTX 5060 Ti, using worker CPUs 0–7, four untimed warmups, cooperative yield hints and batch one. Both arms use the adapter that honors explicit stop IDs. All 704 timed outputs and the per-request verification, proposal and acceptance counts matched. Rates below are the means of the two service-start rates per arm.

| Panel | Requests per start | Decode tok/s, control / candidate | End-to-end tok/s, control / candidate |
|---|---:|---:|---:|
| Short, up to 64 output tokens | 48 | 352.421 / 352.563 | 318.290 / 318.335 |
| Long, up to 256 output tokens | 128 | 342.024 / 342.369 | 328.177 / 328.531 |

Two concurrent 64-token requests also ran under a 25 ms turn budget. Both arms alternated sessions in the same worker, reproduced the independent token sequences, honored a request-specific stop, returned the correct next request and released their 5,514 MiB fixed GPU grant on unload. [Control session switches](sessions-control.json) · [Candidate session switches](sessions-candidate.json)

The former short release in historical suite replays used an adapter that ignored explicit stop IDs on the raw generation task. The short throughput panel in this comparison specifies no stop IDs. On a separate `gsm8k/0` request, both versions received stop ID 51864 and a 64-token budget. The historical release returned 64 tokens. The qualified release returned the exact five-token prefix ending at 51864. The longer response would be invalid under this stop policy. [Identical request, both replies](explicit-stop.json) · [Per-start rates and verified counts](summary.json)
