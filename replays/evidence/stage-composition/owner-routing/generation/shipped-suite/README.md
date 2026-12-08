# Shipped service and local catalog qualification

Every workload used the validated-startup binary and the normal catalog entry point with concurrent artifact hashing. The six panels ran in separate processes, one at a time, on the RTX 5060 Ti. Batch size was one and each service used four warmups and worker CPUs 0–7. The 388 requests matched their exact input and output references, explicit stop policy, model revision and fixed grant. Each rate comes from its designated fresh service start.

All twelve rates reached the original reference. Eight reached the best preceding complete-suite rate at the controller-change cutoff f5f4f9d. Six reached the inclusive prior rate at that cutoff. With this investigation's subsequent matched crossover and intermediate suites added as comparisons, two of twelve reached the highest observation. The table reports differences from this last, strict comparison.

| Panel | Requests | Decode tok/s | End-to-end tok/s | Decode difference | End-to-end difference |
|---|---:|---:|---:|---:|---:|
| 08b-long | 128 | 343.121 | 329.397 | -0.089 | -0.077 |
| 08b-short | 48 | 353.384 | 320.349 | +0.244 | +1.065 |
| 4b-long | 64 | 117.931 | 113.358 | -0.054 | -0.034 |
| 4b-short | 42 | 242.881 | 213.618 | -0.024 | -0.107 |
| 8b-long | 64 | 107.166 | 95.204 | -0.044 | -0.030 |
| 8b-short | 42 | 212.486 | 184.384 | -0.041 | -0.176 |

Artifact hashing occurs before timed generation. The startup and throughput experiments measure distinct phases. The short 0.8B panel exceeded both strict highs. The largest remaining end-to-end difference was 0.176 tok/s on short 8B. None of the long panels met both strict highs in this run.

[Original references and cutoff comparisons](highs.json) · [Previous comparison inputs](comparison-inputs.json) · [Comparison including intermediate trials](all-prior-trials.json)
