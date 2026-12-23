# Native generation across two pauses

The shared generation runner at `8c313524` resumed 45 requests on nine
checkpoints without changing any of the 720 generated IDs. All 240 greedy
log probabilities checked on Qwen3.5 matched exactly. The six other plans
were tested for IDs only.

## Setup

Linux x86-64, one NVIDIA RTX 5060 Ti 16 GiB, CUDA 13.0, cuBLAS 13.
Use the MuxRT 0.2.0 host with rebuilt hybrid and dense CUDA plugins from
the revision above. Both builds used the default architecture list.
[Binary fingerprints](binaries.sha256) identify the test installation.
The previous 0.2.0 worker binaries predate this interface.

The [native continuation probe](../../../benchmarks/decoder_panel/README.md#shared-service-lifetime)
at `f097744b` uses synthetic ID prompts and greedy generation. Import
each original checkpoint with `--context-tokens 1024 --max-sessions 2`.
For each row compare 16 uninterrupted predictions with segments of 1, 7
and 8 predictions from the same live session. At each pause check the
entire prefix and KV position. The 513-token prompt crosses a prefill
window. The 1009-token prompt uses the last available KV entry.

| Report | Direct import | Comparison |
|---|---|---|
| [1](1.json) | SmolLM2-135M-Instruct | IDs |
| [2](2.json) | Qwen3-0.6B | IDs |
| [3](3.json) | Llama-3.2-1B-Instruct | IDs |
| [4](4.json) | SmolLM2-1.7B-Instruct | IDs |
| [5](5.json) | Llama-3.2-3B-Instruct | IDs |
| [6](6.json) | Qwen3-4B | IDs |
| [7](7.json) | Qwen3.5-0.8B | IDs and scores |
| [8](8.json) | Qwen3.5-2B | IDs and scores |
| [9](9.json) | Qwen3.5-4B | IDs and scores |

## Shared service

[Qwen3.5-2B and 4B](paired.json) ran together with the same input IDs.
The client paused both, cancelled one, then submitted a late append to
the cancelled session and out-of-order and oversized appends to the
survivor. All three failed as expected. Corrected appends resumed the
survivor and the cancelled ID was reused for a replacement request.
Both matched isolated generation. The probe repeated this with the roles
reversed and checked the original resource owners after each round.

A separate 300-cycle cancellation and retry loop took 160.17 seconds.
The two workers stayed at 4974 and 9808 MiB across 313 samples each.
Sampling at roughly half-second intervals may miss transient allocations.
The timed loop excludes the pause and resume checks.

Run `bash recheck.sh` here with jq to check stored outputs and bindings.
For a fresh run from the benchmark directory, pass the nine imported
deployment directories in table order.

```sh
bash check-resume-matrix.sh "$HOST" results "$D1" "$D2" "$D3" "$D4" "$D5" "$D6" --scores "$D7" "$D8" "$D9"
bash lifecycle.sh "$HOST" "$HOME/models/Qwen3.5-2B" "$HOME/models/Qwen3.5-4B" 300 --resume
```

The test covers retained sessions in a running process. It does not cover
restart recovery, Torch Export or ONNX requalification, or accuracy and
latency relative to Hyperflare.
