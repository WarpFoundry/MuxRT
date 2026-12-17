# BF16 tensor dispatch replay

RTX 5060 Ti, driver 595.112.07, CUDA 13.0.88. The source was a local SmolLM2-135M-Instruct BF16 single-file checkpoint. Each record identifies the exact matrix and embedding bytes by SHA-256. No weights are included.

From the repository root run the following with a path to the checkpoint.

```sh
for matrix in self_attn.q_proj mlp.up_proj mlp.gate_proj
do
    for trial in 1 2 3
    do
        python3 replays/benchmarks/native_stock/tensor_dispatch.py "$WEIGHTS" \
            --matrix "model.layers.0.$matrix.weight"
    done
done
```

Each process projects embedding rows 0 through 31 directly through one unmodified weight matrix. It bypasses the other model layers. Both launch configurations use 16 FP32 partial sums per output, the same reduction order and a single conversion back to BF16. The harness checks every output against host FMA with the same reduction order. A mismatch stops the replay. Timing covers the projection on the CUDA stream only. Copies, host verification, planning and full-model latency are outside the event interval.

[Initial measurements](initial.jsonl) used 25e01d04 with three samples per candidate and eight calibration steps. [Revised measurements](rounds.jsonl) used 98ea9ec6 with a warmup per candidate, seven alternating rounds per candidate and 18 calibration steps. In each case the next 32 projections run after freezing the choice. These captures reused the compiled executable for the same width across separate process invocations. To replay the initial algorithm, build the same harness against 25e01d04 and change the calibration call to eight steps.

| Matrix | Rows × width | Initial grouped selections | Revised grouped selections | Revised checked outputs after freeze |
| --- | --- | --- | --- | --- |
| Q | 576 × 576 | 1/3 | 0/3 | 55,296 |
| Up | 1536 × 576 | 3/3 | 0/3 | 147,456 |
| Gate | 1536 × 576 | 2/3 | 0/3 | 147,456 |

The revised trials retained the registered vector implementation. The grouped alternative did not clear the 5% latency margin. The small sample and microsecond timings do not establish a speedup. These checks cover operator equivalence on checkpoint data. Full BF16 model quality, prefill, decode and scheduler comparisons remain open.
