# Cooperative scheduling across two busy replicas

The CPU/CUDA service fixture runs a tensor update on each device, then holds both active workers at a controlled boundary. After the socket acknowledges the urgent unpinned request, the fixture releases the expected worker. In the control service, the active request took all eight updates before dispatching the urgent request. With route selection, the chosen worker ran one update, served the urgent request, and resumed the remaining seven. The other worker kept its eight-update turn. Raising the CPU request above the foreground priority moved the handoff to CUDA. The gate makes the dispatch order reproducible and excludes this fixture from latency comparisons. [Dispatch order](routing.json) · [Service fixture](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/scheduler/busy_replicas.py)

A separate warm mixed replay submitted Qwen generation, Whisper audio, BGE embeddings and a decision request simultaneously on the same GPU. Service starts ran serially in control/candidate/candidate/control order. Each arm observed 12 arrivals per role, so nearest-rank P95 equals the worst observation. The two arms reproduced frozen outputs and grants and met every audio deadline. Timing is from scheduled arrival through completion. The generation rate covers active generation requests.

| Controller | Generation, tok/s | Generation P95, ms | Speech P95, ms | Embedding P95, ms | Decision P95, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous | 336.67 | 409.31 | 53.85 | 17.92 | 13.27 |
| Route selection | 337.36 | 407.15 | 55.42 | 17.18 | 17.46 |

The mixed replay measures aggregate service behavior across four distinct models. The causal test for replica selection is the controlled CPU/CUDA fixture above. Recompute the [summary](summary.json) from the [trials](trials.json.gz) with the coincident report's compare function and the first candidate run of the [session-slot crossover](../session-slots/README.md).
