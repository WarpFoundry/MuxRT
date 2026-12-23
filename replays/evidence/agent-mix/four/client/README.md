# Four-way final-output client comparison

A single client measures both engines with the same host clock. The
[previous comparison](../README.md) used an internal MuxRT completion
timestamp and a vLLM async delivery timestamp for phase rates. Keep
those series separate.

## Protocol

The [client](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/client_burst.py) writes
one JSON line containing four requests and stops the clock after reading
four final response lines, before parsing the replies. Serialization of
the input batch, checkpoint loading, and one warmup at each output length
are excluded. Server overhead is included. MuxRT uses the packaged
`run` service without tracing. The [vLLM adapter](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/client_vllm.py)
uses AsyncLLM with final-only token IDs and a Python JSON transport.
These are service measurements. Adapter overhead can affect small gaps.

Each of the 16 groups runs twice, with output limits 1 and 64. The order
alternates by group and is identical across engines. Prompt tokens per
second divide total input tokens by elapsed time for the one-token jobs.
Incremental output tokens per second divide 4,032 additional tokens by
the difference between the two pooled durations. Delivered throughput
divides all 4,096 tokens by the full 64-token duration. The first two
rates are estimates. They include scheduling effects, and the two output
limits can lead to different batching. They cannot identify the actual
first-token timestamp inside a 64-token run.

On an RTX 5060 Ti with driver 595.112.07, both services use identical
checkpoint bytes per precision, the same 64 tokenized tasks (seed 408024),
four 1024-token slots, BF16 KV, greedy selection, no pruning, no prefix
reuse and no speculation. BF16 uses full reduction. NVFP4 uses the
compressed-tensors checkpoint. All run files include the checkpoint
and device fingerprints. MuxRT tune-preview uses the default capacity
policy with no timing record. vLLM 0.35.0 uses its default batching
policy. Each engine starts afresh in each order.

## Reproduction

Use the released directory's binary as CLI, the two local checkpoint
directories as BF and FP, and a Python environment with vLLM installed.
Keep the output directory separate from the checked-in measurements.

```sh
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
export MUXRT_LOCAL_STORAGE=reference
out=$(mktemp -d)
for mode in bf16 nvfp4; do
    model=$BF
    if [ "$mode" = nvfp4 ]; then model=$FP; fi
    python "$T/client_burst.py" "$model" "$out/$mode-vllm.json"
    python "$T/client_burst.py" "$model" "$out/$mode-muxrt.json" --binary "$CLI"
    python "$T/client_burst.py" "$model" "$out/$mode-reverse-muxrt.json" --binary "$CLI"
    python "$T/client_burst.py" "$model" "$out/$mode-reverse-vllm.json"
    python "$T/check_client_burst.py" "$out" "$model" "$mode"
done
```

The [checker](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/check_client_burst.py)
also reads compressed receipts from this directory. It returns nonzero
when a point estimate for either phase fails to improve in either order
or when any correct vLLM response is lost. Its 95% paired bootstrap
intervals resample the 16 groups within each run. They do not account
for repeated runs, driver changes or deployment on other GPUs.

## Results

Rates are tokens per second. Short and lookup scores each have 32
items. The second order reuses exactly the same items.

| Precision | First service | Service | One-token input | Incremental output | Delivered | Short | Lookup |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | vLLM | vLLM | 5770.08 | 187.25 | 160.29 | 27 | 27 |
| BF16 | vLLM | MuxRT | 6101.14 | 193.90 | 166.53 | 28 | 28 |
| BF16 | MuxRT | vLLM | 5740.53 | 187.18 | 160.11 | 27 | 27 |
| BF16 | MuxRT | MuxRT | 6092.92 | 193.77 | 166.40 | 28 | 28 |
| NVFP4 | vLLM | vLLM | 21061.34 | 467.87 | 421.43 | 20 | 11 |
| NVFP4 | vLLM | MuxRT | 25073.44 | 486.43 | 444.53 | 20 | 11 |
| NVFP4 | MuxRT | vLLM | 21586.41 | 466.47 | 421.47 | 20 | 11 |
| NVFP4 | MuxRT | MuxRT | 25024.09 | 484.67 | 442.99 | 20 | 11 |

Both orders retained every vLLM success within each precision. BF16
gained lookup/3 and sort/2. The NVFP4 success sets matched. Every
one-token response matched the first token of its corresponding full
response within each service. Delivered throughput improved by 3.89%
and 3.93% for BF16, 5.48% and 5.11% for NVFP4.

The two checkpoints have different tokenizer file hashes but produced
the same input IDs. NVFP4 scored 31/64 against 56/64 for native BF16.
This does not establish quality parity across checkpoints. The earlier
[asynchronous losses](../stream/split/README.md) remain open.
