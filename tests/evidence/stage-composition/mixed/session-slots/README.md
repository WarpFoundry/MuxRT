# Replica capacity and scheduling under contention

A live CPU/CUDA test filled the CPU replica's last session slot with an idle input stream. The CUDA worker had eight bounded updates left. The updated dispatcher ran one update, yielded to the urgent foreground request, then resumed the remaining seven. With an available CPU slot both controllers placed the urgent request on CPU and finished the eight CUDA updates in one turn. The queue also preserves the current slice when a peer cannot acquire a session on that replica. [Controlled routing results](../replica-yield.json)

A separate four-model crossover replayed simultaneous Qwen3.5 width-three generation, Whisper audio, BGE embeddings and decision requests. Both controllers met all 12 audio deadlines, reproduced the frozen output controls and retained the same fixed grants. At 12 requests per role nearest-rank P95 equals the maximum. The measurements below cover scheduled arrival through response. Generation throughput counts tokens during active generation requests.

| Controller | Generation, tok/s | ASR P95, ms | Generation P95, ms | Embedding P95, ms | Decision P95, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 336.45 | 54.28 | 408.75 | 19.88 | 17.84 |
| Session-aware | 336.75 | 56.89 | 412.29 | 20.97 | 21.21 |

The run order was control, candidate, candidate, control. The routing fixture directly exercises slot exhaustion. The mixed benchmark measures net effects across four distinct workloads and does not isolate the cause of tail latency differences. The [summary](summary.json) includes service binary digests and per-start results. Recheck the [trials](trials.json.gz) with the coincident report's compare function and the first shared-release combo3 reference in the [draft vocabulary crossover](../draft-vocabulary/README.md).
